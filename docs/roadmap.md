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

Later on 2026-12-17, telemetry recording and the deterministic safety evaluation were
brought forward to Phase 6. Telemetry storage became Phase 7, together with the fault
campaigns. Phases 8 to 15 keep their numbers (ADR-027).

| Phase | Title | Status |
|---|---|---|
| 1 | Foundation | Complete (2026-12-15) |
| 2 | Domain schemas and interfaces | Complete (2026-12-15) |
| 3 | HighwayEnv simulation backend | Complete (2026-12-15) |
| 4 | ACC and AEB controllers | Complete (2026-12-17) |
| 5 | Scenarios and fault injection | Complete (2026-12-17) |
| 6 | Telemetry recording and deterministic safety evaluation | Complete (2026-12-17) |
| 7 | Telemetry storage and fault campaigns | Complete (2026-12-17) |
| 8 | Blind ML diagnosis | Complete |
| 9 | Counterfactual validation | Complete (2026-12-30) |
| 10 | Scenario minimization | Complete (2026-12-30) |
| 11 | Regression test generation | Complete (2026-12-30) |
| 12 | Agentic orchestration | Complete (2026-12-30) |
| 13 | Dashboard | Complete (2026-12-31) |
| 14 | Evaluation and release | Evaluated (2026-12-31); licence and tagged release open |
| 15 | Optional: PyTorch research extension | Complete (2026-12-29): CPU telemetry autoencoder |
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

Moved to a later phase: the `TelemetryRecorder` implementation and run metadata
(`ExperimentMetadata` with dependency versions). The metadata was done in Phase 6;
storage is Phase 7. Moved to the fault injection phase (done in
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

## Phase 6: Telemetry recording and deterministic safety evaluation (complete)

Requirements: FR-03, FR-05. No new dependencies. Details:
[safety_metrics.md](safety_metrics.md).

- **Telemetry table.** `telemetry.recording.build_telemetry` turns a run into a private
  `TelemetryTable`: one `TelemetryRow` per control step (10 Hz in the samples). Each row
  holds:
  - ego and target positions and velocities;
  - true, ideal and observed relative distance and velocity;
  - requested, applied and actual acceleration;
  - controller state, AEB activation, collision and scenario events.

  The public result, the true-state trace and the signal trace are cross-checked first.
  `telemetry.metadata` builds `ExperimentMetadata` with dependency versions.
- **Geometry.** `safety.geometry` provides bumper-to-bumper clearance from heading-aware
  bounding boxes, in-path tests by lateral overlap, the target and the collision
  partner.
- **Metrics.** Collision, minimum clearance, minimum valid TTC, minimum time headway, brake
  response time, maximum deceleration, maximum jerk, time below the critical TTC and the
  first violation time. TTC handling is defined for non-closing, stationary and lateral
  cases. Each metric carries a status: valid, lower bound, not applicable or invalid.
- **Requirements and verdicts.**
  - Requirements on all of these metrics, judged SATISFIED, VIOLATED or UNDETERMINED.
  - The oracle settings `configs/safety/eval_v1.json` and the requirement set
    `configs/safety/requirements_extended.json`.
  - A run verdict of PASS, FAIL or INVALID, in which missing or invalid data can never
    pass.
- **Failure signatures.** `FailureSignature` gains the affected actor and an event
  pattern.
- **Plots, CLI and report.**
  - `telemetry.plots` draws six-panel trace plots.
  - The CLI `autotrace-ai evaluate` has `--fault`, `--restore`, `--requirements`,
    `--config` and `--plot`.
  - The example `safety_metrics_report.py` measures 16 runs.
- **Interface change.** `SafetyMetricEvaluator.evaluate` now takes a `TelemetryTable` and
  returns a `SafetyEvaluation` (ADR-032).
- **Data dictionary.** A section lists every signal with its unit, tier and
  availability.

Exit criteria:

- every metric has analytically verifiable tests;
- missing values, short traces, zero time steps and invalid results never pass;
- measured results exist for nominal and failed runs.

Met: 791 tests pass locally on Windows and in CI on Ubuntu and Windows. Golden scenario
hashes and golden run digests are unchanged.

Not done in this phase, by design: no files are written (storage is Phase 7); the
`TelemetryRecorder` protocol still has no implementation, because the table is built
after the run from the three in-memory records.

## Phase 7: Telemetry storage and fault campaigns (complete)

Requirements: FR-04, FR-06 AC9. New dependencies: `duckdb` and `pyarrow`. pandas, also
planned for this phase, was not needed and is not added (ADR-034). Details:
[datasets.md](datasets.md).

- **Experiment store** (`storage`).
  - The public half: a DuckDB catalog and per-run Parquet telemetry, readable by blind
    code. The catalog holds scenarios, base scenarios, runs, failure signatures, dataset
    manifests, partitions, investigations and counterfactual experiments.
  - The ground-truth half: a DuckDB catalog of fault labels, safety evaluations,
    requirement results, run records, recipes, plans and pairs, and Parquet files for
    the telemetry table, the true-state trace and the signal trace.
  - Every run records its run ID, scenario hash, seed, controller name and hash,
    simulator name and version, dependency versions and execution status.
  - Parquet writes are atomic, and per-run catalog commits are ordered so that any
    interruption can be resumed (ADR-034, ADR-035).
- **Sampling** (`scenarios.sampling`). Parameter spaces for the three scenario types,
  with constraints, Latin hypercube or constrained random sampling, and variants
  jittered around each base scenario (ADR-037).
- **Datasets** (`datasets`).
  - Recipes with a configurable sample count and seed.
  - Nominal and faulty runs paired by scenario and seed, with optional restoration
    runs.
  - Private run keys and opaque run IDs; duplicates within a plan and across a store
    are not simulated.
  - Resumable batches (`max_runs`) and retry of failed simulations.
  - Grouped development, validation and held-out evaluation partitions by base
    scenario.
  - Validation and summary statistics with runtime and storage estimates.
- **CLI.** `autotrace-ai generate-dataset` and `autotrace-ai dataset-summary`.
- **Recipes and data.**
  - `configs/datasets/sample_v1.json` (18 runs), committed as the sample store
    `datasets/sample`.
  - `configs/datasets/initial_v1.json` (108 runs), generated into `data/store` and
    validated.
- **Boundary.** The public store modules are blind paths; `storage.private` and
  `datasets` are fault-label readers. Generated runs publish no intervention, because a
  restored component would name the fault.

Measured, `initial_v1` (seed 31415):

- 108 runs completed: 0 simulation failures, 0 invalid runs.
- Verdicts: 33 FAIL and 75 PASS, with 12 collisions.
- Nominal runs: 7 of 36 fail.
- Faulty runs:

  | Fault | Faulty runs | FAIL |
  |---|---|---|
  | F01 | 24 | 10 |
  | F02 | 24 | 8 |
  | F03 | 24 | 8 |

- Runtime: 58.5 s in total, 0.43 s mean per run.
- Storage: 10.5 MB.
- Estimates: about 9 min and 0.1 GB for 1,000 runs, and about 1.5 h and 1 GB for
  10,000 runs (linear extrapolations).

Exit criteria:

- a round-trip test passes;
- public, true-state and label data are in separate files;
- a campaign produces a reproducible dataset in which fault labels appear only in the
  ground-truth store.

Met: 897 tests pass locally on Windows. Two stores generated from the same recipe
have the same dataset digest. The committed sample regenerates to its digest. Golden
scenario hashes and golden run digests are unchanged.

Not done in this phase, by design:

- no runs execute in parallel;
- no thousands-run batch was run;
- investigations and counterfactual experiments have tables and round-trip tests but no
  producer yet (Phases 8 and 9);
- the `TelemetryRecorder` protocol still has no implementation.

## Phase 8: Blind ML diagnosis (complete)

Requirements: FR-07, NFR-02. Delivered in two parts (ADR-040).

### Part A: exploratory analysis and feature engineering (complete, 2026-12-21)

New dependencies: `pandas` and `scikit-learn` (runtime); `pandas-stubs`, `nbformat`,
`nbclient` and `ipykernel` (development) (ADR-038). Details: [features.md](features.md)
and the generated [feature_catalog.md](feature_catalog.md).

- **Package `autotrace_ai.ml`.**
  - Run signals from public telemetry, with variable trace lengths, early termination
    and missing signals handled explicitly.
  - Anchor events from the scenario script (lead braking or a cut-in) and fixed
    event-aligned windows with a presence mask (ADR-039).
  - 33 restricted features from controller-accessible signals, and 12
    simulator-assisted features from true kinematics (`ml.assisted`, simulation only).
    Every feature has a unit, a definition, an interpretation, an availability outside
    simulation and a missing-value rule.
  - Versioned feature tables (pipeline version 1.0.0, specification hash, content
    hash, run-ID hash) cached in the store; the restricted table in the public half,
    the assisted table in the ground-truth half.
  - Median imputation with missing-value indicators and standard scaling, fitted on
    development rows only; grouped folds by base scenario.
- **Exclusions.** Fault IDs, injected fault values, interventions, restoration
  settings, verdicts and every other label-derived column are never feature inputs.
  The boundary test covers the blind `ml` modules, including indirect imports, and a
  test checks that the assisted extraction reads no label or fault-layer column.
- **CLI.** `autotrace-ai extract-features`.
- **Notebooks.** `01_dataset_exploration`, `02_failure_distribution` and
  `03_feature_analysis`, executed, with figures in `docs/figures/eda/`.
- **Recipe.** `configs/datasets/large_v1.json` (1,998 runs, seed 27182).

Measured on `large_v1`:

- 1,998 runs, 0 simulation failures, 0 invalid; 792 FAIL (39.6%) and 1,206 PASS.
- Generation: 1,226 s, 193 MB.
- Feature extraction: restricted 177 s, assisted 242 s; a cached re-read takes about
  1 s.
- Pairs where the nominal run passes and the faulty run fails: F01 66 of 304, F02 114
  of 304, F03 45 of 306.
- Univariate development AUCs (descriptive, not a model): F01 brake response delay
  1.000; F03 relative-speed lag 0.943; F02 largest distance-rate residual 0.781.

Checks: 1,023 tests pass locally on Windows; ruff, format and strict mypy are clean.
Golden scenario hashes and golden run digests are unchanged.

### Part B: diagnosis models (complete)

- **Unsupervised clustering benchmark (complete, 2026-12-22).**
  - Development-only median imputation, missingness indicators and standard scaling.
  - PCA, baseline K-Means and scikit-learn HDBSCAN with parameter selection on
    development and validation failures only.
  - Held-out evaluation on `large_v1`, with hidden fault labels used only by the
    benchmark evaluator.
  - ARI, NMI, silhouette, purity, noise rate and cluster stability.
  - Separate nominal-failure and fault-related-failure scopes.
  - Restricted and simulator-assisted feature-set comparison.
  - PCA scatter plots, cluster profiles and representative telemetry plots.
  - Stored assignments, model metadata and `benchmarks/clustering_results.md`.
  - CLI `autotrace-ai cluster`.
- **Ranked diagnosis (complete, 2026-12-30; ADR-045).**
  - `train-diagnosis`: logistic regression over the restricted features, trained and
    selected on the fault labels of development failures only.
  - `diagnose`: blind; ranks four candidate mechanisms per failed run, each marked as a
    hypothesis, with the trained model and with a label-free baseline (FR-07 AC2).
  - `score-diagnosis`: a separate step that scores the stored diagnoses on validation and
    held-out evaluation failures (FR-07 AC3). Results:
    `benchmarks/diagnosis_results.md`.

Exit criteria for this clustering increment: evaluation metrics are produced by a
documented command; hidden labels are excluded from fitting and selection; the
boundary check still passes. Met by the clustering benchmark.

## Phase 9: Counterfactual validation (complete)

Requirements: FR-08. Completed 2026-12-30; ADR-046.

- Blind investigation engine: reproduction, hypotheses from telemetry, single-component
  repairs, optional paired repairs, a run with every component nominal, and optional
  easier environments as context.
- Deterministic rule: supported, not supported, inconclusive. The records reject a status
  that does not follow from its runs.
- Budget, duplicate prevention, termination conditions; rule-guided and random strategies.
- Several synthetic faults at once, to study interaction.
- `autotrace-ai investigate`, with JSON and Markdown reports and the lineage of runs.
- [Demonstration](counterfactual_demo.md) on each fault mechanism, two interacting pairs of
  faults and a failure without a fault.

- **Strategy benchmark (complete, 2026-12-30; ADR-047).** `strategy-benchmark` compares
  learned, rule-based and random orders of the tests on fresh failures, including unseen
  scenario types and two faults at once. Result: fewer simulations on known scenario types,
  no advantage on unseen ones ([strategy_benchmark.md](strategy_benchmark.md)).

Exit criteria: for a known injected fault, the matching counterfactual is judged
supported and an unrelated one is not. Met: `tests/integration/test_counterfactual.py`.

## Phase 10: Scenario minimization (complete)

Requirements: FR-09. No new dependencies. See [minimization.md](minimization.md) and ADR-048.

- Hierarchical delta debugging over optional actors, events and configuration, including the
  time after the failure, with a run budget; optional bounded rounding of numbers.
- A preservation predicate on the violated requirements, the affected actor, the triggering
  event, the event sequence and the timing.
- `autotrace-ai minimize`, an exported scenario file and a record of every attempt.
- Two scenarios with much background traffic and a
  [demonstration](minimization_demo.md) on real failed runs.

Exit criteria: the minimized scenario reproduces the failure and is no larger than the
original. Met; tests run the exported scenario again with the original defect.

## Phase 11: Regression test generation (complete)

Requirements: FR-10. New development dependency: `pytest-cov`. See
[regression.md](regression.md) and ADR-049.

- Versions of the driving software: a reference, three with an intentional synthetic defect in
  their own code or configuration, and a corrected one.
- `autotrace-ai regression export` turns a minimized failure or a passed scenario into a JSON
  definition; `regression run` compares two versions, classifies each case and stores the result.
- Three failure cases, one per initial defect type, and six nominal cases.
- GitHub Actions for code quality, tests with coverage, deterministic simulations and
  regression tests, with artifacts.

Exit criteria: a generated test runs under `uv run pytest` and detects the failure. Met.

## Phase 12: Agentic orchestration (complete)

Requirements: FR-11, FR-13. New dependencies: `langgraph`, `langchain-openai`. See
[agent.md](agent.md) and ADR-050.

- LangGraph workflow over ten typed tools that call the existing engines, with a budget, an
  iteration limit and approval by a person for expensive experiments.
- Fixed rules by default; optionally a language model through OpenRouter.
- Every finding cites runs and metrics and is checked by code before it is reported.
- 39 evaluation questions and 15 paraphrases, scored without a language model as judge.
- `autotrace-ai agent ask` and `agent evaluate`, and a [demonstration](agent_demo.md).

Exit criteria: the end-to-end workflow passes in CI without an API key. The tests that do so
pass locally; mocked models stand in for real ones.

Open: no language model has been evaluated, and the agent does not export regression cases.

## Phase 13: Dashboard (complete)

Requirements: FR-12. New dependencies: `streamlit`, `plotly`. See [dashboard.md](dashboard.md)
and ADR-051.

- Ten blind pages over the existing engines, and a separate page for hidden labels.
- Experiments run in the background, without duplicates, bounded and with approval.
- Tests drive the pages with Streamlit's AppTest and real simulations.

Exit criteria: the dashboard starts and displays a stored run and its findings. Checked in
Chrome with the sample data and with the full experiment store.

## Phase 14: Evaluation and release (evaluated; release open)

Requirements: NFR-05, NFR-08, NFR-10.

- `release-benchmark`: every part measured on a fresh dataset, with seeds and hashes, in
  [release_results.md](../benchmarks/release_results.md).
- `quick-demo`, the CPU container, a deployment workflow, the traceability matrix and the
  licence inventory (ADR-052, [deployment.md](deployment.md)).
- Results, open issues and the readiness assessment: [validation_report.md](validation_report.md).

Open: a licence, which only the owner can choose, a tagged release, and the gaps named in
[traceability.md](traceability.md).

Exit criteria: a reader can reproduce every published number from the README.

## Phase 15: Optional PyTorch research extension (complete)

- Optional CPU PyTorch extra `cpu`, with `torch==2.16.0+cpu` on Windows/Linux.
- Event-aligned 81-step, six-channel telemetry sequences for restricted and
  simulator-assisted inputs.
- Development-fitted normalization and valid-sample masks.
- Lightweight 1D convolutional autoencoder with a 24-dimensional latent vector,
  redesigned on 2026-12-30 (ADR-043): the first version averaged over time and could
  only reconstruct constant signals.
- Held-out reconstruction error against a flat-line baseline, over three training seeds.
- Masked reconstruction loss, reproducible training, validation early stopping,
  checkpoints, embeddings and CPU inference timing.
- K-Means and HDBSCAN clustering over learned embeddings, benchmarked against the
  engineered features with the same preprocessing, selection and hidden-label evaluator.
- Actual `large_v1` comparison report at
  [benchmarks/telemetry_autoencoder_results.md](../benchmarks/telemetry_autoencoder_results.md).
- Main application remains runnable without PyTorch; the optional command is
  `uv run --extra cpu autotrace-ai autoencoder`.

## Later: Optional CARLA backend

- A second `SimulationBackend` adapter for CARLA, as described in
  [architecture.md](architecture.md#adding-carla). Not scheduled; nothing in this
  repository has been run against CARLA.
