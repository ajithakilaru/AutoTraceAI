# Roadmap

One phase is implemented at a time. A phase is complete when its exit criteria are met,
lint, type check and tests pass, and this file and the affected documents are updated.

Phases were renumbered on 2026-12-15: the foundation, first recorded as Phase 0, is
Phase 1, and a new Phase 2 for schemas and interfaces was inserted. Later phases moved
up by two. See ADR-009 in [decisions.md](decisions.md) for the mapping.

| Phase | Title | Status |
|---|---|---|
| 1 | Foundation | Complete (2026-12-15) |
| 2 | Domain schemas and interfaces | Complete (2026-12-15) |
| 3 | HighwayEnv simulation backend | Complete (2026-12-15) |
| 4 | Telemetry storage | Not started |
| 5 | Deterministic safety metrics | Not started |
| 6 | Fault injection and campaigns | Not started |
| 7 | Blind ML diagnosis | Not started |
| 8 | Counterfactual validation | Not started |
| 9 | Scenario minimization | Not started |
| 10 | Regression test generation | Not started |
| 11 | Agentic orchestration | Not started |
| 12 | Dashboard | Not started |
| 13 | Evaluation and release | Not started |
| 14 | Optional: PyTorch research extension | Not started |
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

Moved to Phase 4: the `TelemetryRecorder` implementation and run metadata
(`ExperimentMetadata` with dependency versions); results are kept in memory for now.
Moved to Phase 6: inserting the `FaultInjector` into the loop; every run is nominal.

Open items:

- Rendering tests have run on Windows only. On display-less Linux CI they rely on SDL's
  `offscreen` driver being present in the pygame-ce wheel; the first CI run will show.
- Cross-platform bit-identical trajectories have not been checked.

## Phase 4: Telemetry storage

Requirements: FR-03, FR-04. New dependencies: `pandas`, `pyarrow`, `duckdb`.

- In-memory `TelemetryRecorder` and `ExperimentMetadata` with dependency versions
  (moved from Phase 3).
- Parquet writer and reader for the public result, the true-kinematics trace and the
  fault label, each in its own file.
- DuckDB queries across runs.

Exit criteria: a round-trip test passes; the three kinds of data are in separate files.

## Phase 5: Deterministic safety metrics

Requirements: FR-05. New dependencies: `scipy` if needed.

- `SafetyMetricEvaluator` for collision, minimum distance, time-to-collision and time headway.
- Construction of the public `FailureSignature` from the results.

Exit criteria: every metric has unit tests with hand-calculated expected values.

## Phase 6: Fault injection and campaigns

Requirements: FR-06.

- `FaultInjector` implementations for the three fault mechanisms, inserted into
  `run_scenario` between sensor and controller and between controller and backend.
- Campaign runner that sweeps scenarios, seeds and faults to build a dataset.

Exit criteria: a nominal run is unchanged by the injection layer; each fault changes
the run in the documented way; fault labels appear only in the ground-truth store.

## Phase 7: Blind ML diagnosis

Requirements: FR-07, NFR-02. New dependencies: `scikit-learn`.

- Feature extraction from public telemetry and failure signatures.
- Anomaly detection, clustering of failures and classification of candidate mechanisms.
- Offline evaluation against ground truth on held-out runs.

Exit criteria: evaluation metrics are produced by a documented command; the boundary
check still passes.

## Phase 8: Counterfactual validation

Requirements: FR-08.

- Single-factor counterfactual scenario construction.
- Deterministic verdict rule: supported, not supported, inconclusive.

Exit criteria: for a known injected fault, the matching counterfactual is judged
supported and an unrelated one is not.

## Phase 9: Scenario minimization

Requirements: FR-09.

- Delta-debugging style reduction over scenario elements and duration, with a run budget.

Exit criteria: the minimized scenario reproduces the failure and is no larger than the original.

## Phase 10: Regression test generation

Requirements: FR-10.

- Emit a pytest test and scenario file from a minimized scenario.

Exit criteria: a generated test runs under `uv run pytest` and detects the failure.

## Phase 11: Agentic orchestration

Requirements: FR-11, FR-13. New dependencies: `langgraph`.

- LangGraph workflow over typed tools for the steps of phases 5 to 10.
- Deterministic policy so the workflow runs without an LLM.
- Diagnosis report.

Exit criteria: the end-to-end workflow passes in CI without an API key.

## Phase 12: Dashboard

Requirements: FR-12. New dependencies: `streamlit`, `plotly`.

- Run browser, telemetry plots, diagnosis report view.

Exit criteria: the dashboard starts and displays a stored run and its findings.

## Phase 13: Evaluation and release

Requirements: NFR-05, NFR-08, NFR-10.

- Reproducible benchmark campaign; results published with seeds and hashes.
- Documentation pass, license, tagged release.

Exit criteria: a reader can reproduce every published number from the README.

## Phase 14: Optional PyTorch research extension

- Sequence models over telemetry as an alternative diagnosis backend, compared against
  the scikit-learn baseline under the same evaluation protocol.

## Later: Optional CARLA backend

- A second `SimulationBackend` adapter for CARLA, as described in
  [architecture.md](architecture.md#adding-carla). Not scheduled; nothing in this
  repository has been run against CARLA.
