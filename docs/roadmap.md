# Roadmap

One phase is implemented at a time. A phase is complete when its exit criteria are met,
lint, type check and tests pass, and this file and the affected documents are updated.

Phases were renumbered on 2026-12-15: the foundation, first recorded as Phase 0, is
Phase 1, and a new Phase 2 for schemas and interfaces was inserted. Later phases moved
up by two. See ADR-009 in [decisions.md](decisions.md) for the mapping.

On 2026-12-17 a new Phase 4, ACC and AEB controllers, was inserted and the later phases
moved up by one: old 4 to 14 are now 5 to 15 (ADR-018).

Later on 2026-12-17 scenarios and fault injection were brought forward to Phase 5.
Telemetry storage moved to Phase 6. Safety metrics moved to Phase 7, which also takes
the fault campaign runner. Phases 8 to 15 keep their numbers (ADR-022).

| Phase | Title | Status |
|---|---|---|
| 1 | Foundation | Complete (2026-12-15) |
| 2 | Domain schemas and interfaces | Complete (2026-12-15) |
| 3 | HighwayEnv simulation backend | Complete (2026-12-15) |
| 4 | ACC and AEB controllers | Complete (2026-12-17) |
| 5 | Scenarios and fault injection | Complete (2026-12-17) |
| 6 | Telemetry storage | Not started |
| 7 | Deterministic safety metrics and fault campaigns | Not started |
| 8 | Blind ML diagnosis | Not started |
| 9 | Counterfactual validation | Not started |
| 10 | Scenario minimization | Not started |
| 11 | Regression test generation | Not started |
| 12 | Agentic orchestration | Not started |
| 13 | Dashboard | Not started |
| 14 | Evaluation and release | Not started |
| 15 | Optional: PyTorch research extension | Not started |
| Later | Optional: CARLA backend | Not scheduled |

## Phase 1: Foundation (complete)

Project skeleton, tooling and design documents.

- uv project on Python 3.11, src-layout package `autotrace_ai` with placeholder subpackages.
- Configuration models, YAML loading and configuration hash (`autotrace_ai.config`).
- Pytest, Ruff and strict mypy configured; smoke tests; GitHub Actions workflow.
- `CLAUDE.md`, README and the documents in `docs/`.

Exit criteria: lint, format check, type check and tests pass locally and in CI. Met;
the first CI run passed on Ubuntu and Windows.

Open item carried forward: no license has been chosen.

## Phase 2: Domain schemas and interfaces (complete)

Requirements: FR-14, and the schema parts of NFR-01, NFR-02 and NFR-04. No new dependencies.

- Public schemas in `autotrace_ai.schemas`: `ScenarioConfig`, `VehicleConfig`,
  `TrafficActorConfig`, `ScenarioEvent` (speed change and lane change), `SimulationConfig`,
  `ControllerConfig`, `SafetyRequirement`, `VehicleObservation`, `ControllerAction`,
  `TelemetrySample`, `SimulationResult`, `FailureSignature`, `ExperimentMetadata`.
- Private schemas in `autotrace_ai.ground_truth`: `FaultConfig`, `ExperimentSpec`,
  `ExperimentGroundTruth`, `WorldState`, `ActorState`, `GroundTruthTrace`,
  `SafetyMetricResult`.
- Three scenario types (emergency braking, cut-in, stop-and-go), nominal operation and
  three fault mechanisms (braking response delay, distance observation bias, relative
  velocity observation delay), as configuration only.
- Validation of units, parameter ranges, duration, actor references and event timing.
- Deterministic scenario and experiment hashing.
- Protocol interfaces: `SimulationBackend`, `DrivingController`, `ObservationProcessor`,
  `FaultInjector`, `TelemetryRecorder`, `SafetyMetricEvaluator`.
- JSON serialisation; example files in `configs/scenarios/` and `configs/faults/`.
- Generated [data dictionary](data_dictionary.md).
- Automated check that blind code does not import ground truth, brought forward from
  the ML phase.

Exit criteria: positive and negative validation tests pass; the three example scenarios
load; the data dictionary matches the models. Met: 255 tests pass.

Not done in this phase, by instruction: no simulation behaviour. No interface has an
implementation yet.

## Phase 3: HighwayEnv simulation backend (complete)

Requirements: FR-01, FR-02, FR-15. New dependencies: `highway-env` 1.12.2, `gymnasium`
1.4.0, `numpy`, `pillow` (GIF writing). Details: [simulation.md](simulation.md).

- `HighwayEnvBackend`, implementing `SimulationBackend`: straight multi-lane road with
  configurable lane count and width; ego and traffic actors with their geometry, limits
  and initial state; scripted speed and lane changes; fixed physics and control rates;
  continuous acceleration and steering commands with saturation; seeded reset; step;
  termination at collision or duration; idempotent close.
- Headless by default; optional offscreen RGB rendering.
- True position, lateral position, lane, speed, acceleration, heading and collision
  status read from HighwayEnv's vehicle state, never from rewards.
- `IdealLeadObservationProcessor`, a fault-free lead-vehicle sensor.
- Deterministic, simulation-only test controllers: constant acceleration and a simple
  linear adaptive cruise controller.
- `run_scenario`: closed loop returning aligned telemetry and true-state trace.
- CLI `autotrace-ai simulate`, optional GIF output; `examples/simulation_smoke.py`.
- Integration tests for initialization, closed-form kinematics at several rate pairs,
  scripted actors, termination, reproducibility, headless and rendered execution,
  and failure reporting.

Exit criteria: the same scenario and seed give identical results in a test; all three
example scenarios run headless. Met: 319 tests pass.

Moved to the telemetry storage phase (now Phase 6): the `TelemetryRecorder`
implementation and run metadata (`ExperimentMetadata` with dependency versions);
results are kept in memory for now. Moved to the fault injection phase (done in
Phase 5): inserting the `FaultInjector` into the loop; every run was nominal.

Follow-up, resolving the open items of this phase:

- Linux rendering: the full suite, including the rendering tests, passed on Linux CI
  without a display (2026-12-16). CI now also renders a demonstration GIF on each
  platform and uploads it as an artifact.
- Cross-platform reproducibility: `RunOutcome.trace_digest` and a golden-run test over
  six reference runs, run by CI on Linux and Windows against one reference file.
- HighwayEnv internals: version pinned to `>=1.12.2,<1.13`, a contract test for every
  internal the adapter uses, and an upgrade procedure in [simulation.md](simulation.md).
- Exit criterion: CI passes on both platforms. Locally on Windows: 348 tests pass.

## Phase 4: ACC and AEB controllers (complete)

Requirements: FR-02, FR-16. New dependency: `matplotlib` (telemetry plots). Details:
[controllers.md](controllers.md).

- `AccAebController` in the new blind package `autotrace_ai.control`: a constant-time-
  headway ACC law, an AEB supervisor with TTC and needed-deceleration triggers that
  account for an estimated lead deceleration, and arbitration in which AEB overrides
  the ACC.
- Acceleration, braking and jerk limits; the jerk limit is not applied while AEB is
  active, a documented exception.
- Explicit states FREE_DRIVING, FOLLOWING, EMERGENCY_BRAKING and STOPPED, with
  transition rules, hysteresis on AEB release, a drive-off gate and a defined reset.
- Telemetry records the requested acceleration, the final command, the state and AEB
  activation (`ControllerStatus`, via the new `DrivingController.status()`).
- Nominal tuning `configs/controllers/v1_clean.json`, embedded in every example
  scenario; `ControllerConfig` now holds the set speed and a named `ControllerParameters`.
- CLI: the controller is the default, `--controller-parameters` swaps the tuning and
  `--plot` writes speed, gap, acceleration and state plots evaluated from ground truth.
- Tests for free driving, following, lead deceleration, emergency braking, cut-in,
  stationary vehicles, zero relative speed, invalid observations and numerical
  boundaries, plus closed-loop runs judged from the true trace.
- Replaced: the Phase 3 `SimpleAdaptiveCruiseController`, whose control law is the ACC
  part of the new controller. Golden scenario hashes and golden runs were regenerated
  on purpose because the controller configuration and behaviour changed.

Exit criteria: all three example scenarios complete without collision and with a true
gap of at least 2 m; the ACC alone collides in emergency braking, so the AEB is
exercised; telemetry plots come from actual runs. Met: 449 tests pass.

Not done in this phase, by instruction: no faults.

## Phase 5: Scenarios and fault injection (complete)

Requirements: FR-01, FR-06, FR-17. No new dependencies. Details: [faults.md](faults.md)
and [simulation.md](simulation.md#scenario-builders-and-feasibility).

- **Scenario builders.** The new public package `autotrace_ai.scenarios` has builders
  for emergency braking, cut-in and stop-and-go. With default arguments they reproduce
  the example files exactly.
- **Background traffic.** Actors can be marked `background`. Background actors have
  explicitly scheduled events, the scenario-type rules ignore them, and
  `without_background()` removes them. `background_traffic()` uses a seeded generator.
- **Feasibility checks** beyond the schema: road-start placement, no actor behind the
  ego in its lane, no lane change below 0.5 m/s, and no predicted conflicts between
  scripted actors.
- **Synthetic faults** F00 to F03 in `autotrace_ai.faults`, as research constructs:
  - F01 braking response delay (brake part only);
  - F02 distance observation bias;
  - F03 relative velocity observation delay.

  The delays use a time-indexed delay line with documented arrival, activation,
  initialisation and reset rules. Severity and activation time are configurable.
- **Injection in the loop.** `SyntheticFaultInjector` sits between sensor and controller
  and between controller and backend.
- **Component interventions.** The public `Intervention` restores components to nominal
  without revealing the fault configuration, for counterfactuals in Phase 9.
- **Recorded signals.** A private `SignalTrace` per run holds the true and perceived
  observation and the commanded and applied action.
- **Paired runs.** `run_pair` runs one unchanged scenario with the same seed, nominally
  and with a fault. `compare` reports observed behaviour without safety verdicts.
- **CLI and examples.** `autotrace-ai compare`, with `--restore` and `--plot`; the
  examples `paired_fault_run.py` and `fault_severity_sweep.py`.
- **Sample configurations.** Fault files at several severities and a late onset; two
  scenarios with background traffic; one scenario that fails without a fault.
- **Boundary.** `scenarios` is on the blind list, and an allowlist names the only
  modules that may import fault labels.
- **Hashes.** The new `background` field changed the three golden scenario hashes, on
  purpose. All golden trace digests are unchanged.

Exit criteria:

- a nominal run through the injection layer is bit-identical to the golden runs;
- each fault changes the controller's signals exactly as documented;
- restoring the faulty component reproduces the nominal run;
- fault information is absent from the public telemetry;
- every sample configuration's observed outcome is checked.

Met: 614 tests pass locally on Windows and in CI on Ubuntu and Windows.

Not done in this phase, by instruction or by design:

- no safety verdicts; the comparison reports observations;
- no storage, so results stay in memory;
- no campaigns over many seeds.

## Phase 6: Telemetry storage

Requirements: FR-03, FR-04. New dependencies: `pandas`, `pyarrow`, `duckdb`.

- In-memory `TelemetryRecorder` and `ExperimentMetadata` with dependency versions
  (moved from Phase 3).
- Parquet writer and reader for the public result, the true-kinematics trace, the signal
  trace and the fault label, each in its own file.
- DuckDB queries across runs.

Exit criteria: a round-trip test passes; public, true-state and label data are in
separate files.

## Phase 7: Deterministic safety metrics and fault campaigns

Requirements: FR-05, FR-06 (campaigns). New dependencies: `scipy` if needed.

- `SafetyMetricEvaluator` for collision, minimum distance, time-to-collision and time headway.
- Construction of the public `FailureSignature` from the results.
- Campaign runner that sweeps scenarios, seeds and faults to build a stored dataset,
  with opaque run identifiers.

Exit criteria: every metric has unit tests with hand-calculated expected values; a
campaign produces a reproducible dataset in which fault labels appear only in the
ground-truth store.

## Phase 8: Blind ML diagnosis

Requirements: FR-07, NFR-02. New dependencies: `scikit-learn`.

- Feature extraction from public telemetry and failure signatures.
- Anomaly detection, clustering of failures and classification of candidate mechanisms.
- Offline evaluation against ground truth on held-out runs.

Exit criteria: evaluation metrics are produced by a documented command; the boundary
check still passes.

## Phase 9: Counterfactual validation

Requirements: FR-08.

- Single-factor counterfactual scenario construction.
- Deterministic verdict rule: supported, not supported, inconclusive.

Exit criteria: for a known injected fault, the matching counterfactual is judged
supported and an unrelated one is not.

## Phase 10: Scenario minimization

Requirements: FR-09.

- Delta-debugging style reduction over scenario elements and duration, with a run budget.

Exit criteria: the minimized scenario reproduces the failure and is no larger than the original.

## Phase 11: Regression test generation

Requirements: FR-10.

- Emit a pytest test and scenario file from a minimized scenario.

Exit criteria: a generated test runs under `uv run pytest` and detects the failure.

## Phase 12: Agentic orchestration

Requirements: FR-11, FR-13. New dependencies: `langgraph`.

- LangGraph workflow over typed tools for the steps of phases 5 to 11.
- Deterministic policy so the workflow runs without an LLM.
- Diagnosis report.

Exit criteria: the end-to-end workflow passes in CI without an API key.

## Phase 13: Dashboard

Requirements: FR-12. New dependencies: `streamlit`, `plotly`.

- Run browser, telemetry plots, diagnosis report view.

Exit criteria: the dashboard starts and displays a stored run and its findings.

## Phase 14: Evaluation and release

Requirements: NFR-05, NFR-08, NFR-10.

- Reproducible benchmark campaign; results published with seeds and hashes.
- Documentation pass, license, tagged release.

Exit criteria: a reader can reproduce every published number from the README.

## Phase 15: Optional PyTorch research extension

- Sequence models over telemetry as an alternative diagnosis backend, compared against
  the scikit-learn baseline under the same evaluation protocol.

## Later: Optional CARLA backend

- A second `SimulationBackend` adapter for CARLA, as described in
  [architecture.md](architecture.md#adding-carla). Not scheduled; nothing in this
  repository has been run against CARLA.
