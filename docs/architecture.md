# Architecture

This document describes the target architecture. On 2026-12-30 these exist:

- the configuration module, the domain schemas and the interfaces;
- the HighwayEnv simulation backend (see [simulation.md](simulation.md));
- the ACC/AEB controller (see [controllers.md](controllers.md));
- scenario builders, fault injection and paired runs (see [faults.md](faults.md));
- the telemetry table, the deterministic safety oracle and failure signatures (see
  [safety_metrics.md](safety_metrics.md));
- the experiment store and dataset generation (see [datasets.md](datasets.md));
- feature engineering (see [features.md](features.md)), failure clustering with its
  benchmark, and the optional telemetry autoencoder.

The `TelemetryRecorder` interface has no implementation: the run loop records telemetry
itself. [roadmap.md](roadmap.md) lists the phases that are still open. Field-level detail is in the
[data dictionary](data_dictionary.md).

## Principles

1. **Ground truth is walled off.** The simulator knows the true state of the world and
   which fault was injected. The diagnosis must know neither. Hidden data lives in its
   own package, and blind components cannot import it.
2. **Safety logic is deterministic.** Metrics, failure verdicts and counterfactual
   verdicts are plain functions of recorded data. No ML model and no LLM takes part.
3. **Evidence before claims.** ML produces hypotheses. A hypothesis becomes a supported
   contributing factor only when a counterfactual simulation backs it.
4. **Everything is reproducible.** A run is defined by its scenario hash, which covers
   the seed, and by its dependency versions.
5. **The LLM orchestrates and explains.** It chooses which tool to call next and writes
   the summary. It produces no numbers.
6. **The simulator is replaceable.** One adapter knows the simulator. Everything else
   works on simulator-independent schemas.

## Three tiers of data

| Tier | Contents | Package | Readers |
|---|---|---|---|
| Public | Scenario, telemetry (ego motion, perceived lead, commands), run metadata, failure signature, component interventions | `schemas` | Everyone, including blind diagnosis |
| True kinematics | True state of every vehicle per step; true and perceived controller signals; telemetry table; safety metric values and evaluation | `ground_truth.reference`, `ground_truth.telemetry`, `ground_truth.evaluation` | Execution loop, safety oracle |
| Fault labels | Fault type and parameters; experiment hash; intervention applied; dataset recipes, plans and pairs | `ground_truth.faults`, `ground_truth.dataset` | Execution layer (fault injection, dataset generation), offline scoring |

True kinematics carry no fault label, but they are hidden from the diagnosis all the
same: comparing the true distance with the perceived distance would reveal an
observation fault directly. The safety oracle needs them, because a biased observation
must not be able to hide a real violation. What the oracle passes on to the blind side
is the `FailureSignature`: which requirements failed and when, with context taken only
from the ego's own measurements.

## Module responsibilities

| Module | Responsibility | Phase |
|---|---|---|
| `config` | Project settings, YAML loading. | 1 (done) |
| `hashing` | Canonical JSON and SHA-256 for any model. | 2 (done) |
| `schemas` | Public domain models, validation, JSON I/O, scenario hash. | 2 (done) |
| `ground_truth` | Private models: fault configuration, experiment label, true state, signal trace, telemetry table, safety evaluation, dataset recipe and record. | 2, 5, 6, 7 (done) |
| `interfaces` | Protocols between components: `blind` and `execution`. | 2 (done) |
| `data_dictionary` | Generates `docs/data_dictionary.md` from the models. | 2 (done) |
| `simulation` | HighwayEnv backend adapter, ideal observation processor, open-loop test controller, run loop with fault layer, telemetry plots. | 3, 5 (done) |
| `control` | Simulation-only ACC/AEB controller: control laws, states, arbitration, limits. Blind. | 4 (done) |
| `scenarios` | Scenario builders, background traffic, feasibility checks, parameter spaces with Latin hypercube and constrained random sampling. Public, blind. | 5, 7 (done) |
| `faults` | Synthetic fault mechanisms, delay buffers, the fault injector, single and paired experiment runs. Execution layer. | 5 (done) |
| `cli` | `autotrace-ai simulate`, `compare`, `evaluate`, `generate-dataset`, `dataset-summary` and `extract-features`. | 3–8 (done) |
| `telemetry` | Telemetry table from a run's records, consistency checks, run metadata, trace plots. Execution side. | 6 (done) |
| `safety` | Deterministic safety oracle: geometry, metrics, requirements, verdict, failure signatures, report formatting. Reads true kinematics, never fault labels. | 6 (done) |
| `storage` | The experiment store: `public` (DuckDB catalog, Parquet telemetry; blind-readable) and `private` (labels, true kinematics, evaluations, plans). | 7 (done) |
| `datasets` | Dataset plans (sampling, variants, faults, pairs, run keys), grouped partitions, incremental generation with resume, validation and summary statistics. `datasets.analysis` joins runs with their labels and evaluations for the exploratory notebooks. Execution layer. | 7, 8 (done) |
| `ml` | Feature engineering ([features.md](features.md)): run signals, event-aligned windows, the restricted feature set from public telemetry, versioned feature tables, development-only imputation and scaling, grouped folds, the generated feature catalog. `ml.clustering` implements blind PCA, K-Means and HDBSCAN. Blind, except `ml.assisted`, which computes the simulator-assisted set from true kinematics and never reads labels. | 8 part A and clustering (done) |
| `ml.autoencoder` | Optional CPU PyTorch 1D convolutional telemetry autoencoder, sequence normalization/masking, checkpointing, latent embeddings and embedding clustering. Imports PyTorch only when the optional command is invoked. Blind: assisted sequences come from a loader in `ml.assisted`. | 15 (done) |
| `benchmarks` | Comparison of counterfactual test orders on fresh failures (ADR-047). Offline hidden-label evaluation of clustering and of stored diagnoses. It reads fault labels only after the blind side has finished, and stores its scores in the ground-truth half. | 8 (done) |
| `training` | Trains the supervised diagnosis model on the fault labels of development failures; refuses labels of other partitions. Trains the order of counterfactual tests on outcomes of development investigations, without labels. | 8 part B (done) |
| `diagnosis` | Ranked hypotheses for failed runs from the restricted features, by a stored model and by a label-free baseline. Blind. | 8 part B (done) |
| `counterfactual` | Blind investigation engine: hypotheses from telemetry, component repairs, evidence, findings, strategies and the public report. Reaches the simulator only through `interfaces.blind.CounterfactualSimulator`. | 9 (done) |
| `minimization` | Blind reduction of a failing scenario by delta debugging: rules and dependencies, failure predicate, search, optional rounding and report. Uses the same protocol as `counterfactual`. | 10 (done) |
| `systems` | Versions of the observation processing and controller, three with an intentional synthetic defect. | 11 (done) |
| `regression` | Blind: case definitions, suite runner, classification and report. Reaches the simulator only through `interfaces.blind.SystemRunner`; `faults.regression` implements and stores it. | 11 (done) |
| `agents` | LangGraph workflow, typed tools, fixed-rule and language model policies, claim check, report and evaluation ([agent.md](agent.md)). Blind: reaches the simulator only through `interfaces.blind.StoredRunSimulators`, which `faults.agent` implements. | 12 (done) |
| `dashboard` | Streamlit pages and Plotly figures ([dashboard.md](dashboard.md)), the job runner and cached reading of stored results. Blind: starts experiments only through the `Workbench` protocol in `dashboard.services`, which `faults.dashboard` implements. The page with hidden labels is `benchmarks.evaluation_page`. | 13 (done) |

## Interfaces

All six are `typing.Protocol` classes, so an implementation needs the right methods and
no base class.

| Interface | Module | Input | Output |
|---|---|---|---|
| `SimulationBackend` | `interfaces.execution` | `ScenarioConfig`, then `ControllerAction` per step | `WorldState` |
| `ObservationProcessor` | `interfaces.execution` | `WorldState` | fault-free `VehicleObservation` |
| `FaultInjector` | `interfaces.execution` | `FaultConfig` and optional `Intervention`; observation or action | perturbed observation or action |
| `DrivingController` | `interfaces.blind` | `VehicleObservation` | `ControllerAction`; `status()` gives the `ControllerStatus` behind it |
| `TelemetryRecorder` | `interfaces.execution` | `TelemetrySample` and `WorldState` per step | `SimulationResult` and `GroundTruthTrace` |
| `SafetyMetricEvaluator` | `interfaces.execution` | `TelemetryTable`, `SafetyRequirement` list | `SafetyEvaluation`: metrics, one `SafetyMetricResult` per requirement, verdict |

The controller sits on the blind side: it is handed the processed, possibly faulty
observation and has no way to ask for true state.

## Component view

```mermaid
flowchart TB
    subgraph EXEC["Execution loop (sees ground truth)"]
        backend["SimulationBackend<br/>HighwayEnv adapter, later CARLA"]
        obs[ObservationProcessor]
        inject[FaultInjector]
        rec[TelemetryRecorder]
    end

    ctrl["DrivingController<br/>(blind)"]

    subgraph STORE["Stores"]
        pub[("public<br/>SimulationResult")]
        ref[("true kinematics<br/>GroundTruthTrace")]
        lab[("fault label<br/>ExperimentGroundTruth")]
    end

    oracle["SafetyMetricEvaluator<br/>(deterministic oracle)"]
    sig["FailureSignature"]

    subgraph BLIND["Blind side (public data only)"]
        diagnosis[diagnosis]
        counterfactual[counterfactual]
        minimization[minimization]
        regression[regression]
        agents[agents]
    end

    scoring["offline scoring of diagnoses"]
    training["training<br/>(development labels only)"]

    backend -->|WorldState| obs
    obs -->|ideal observation| inject
    inject -->|observation| ctrl
    ctrl -->|action| inject
    inject -->|applied action| backend
    backend --> rec
    ctrl --> rec
    rec --> pub
    rec --> ref
    inject -.->|configured from| lab

    pub --> oracle
    ref --> oracle
    oracle --> sig

    pub --> diagnosis
    sig --> diagnosis
    diagnosis --> counterfactual
    counterfactual --> minimization
    minimization --> regression
    agents -.->|typed tools| diagnosis
    agents -.->|typed tools| counterfactual
    agents -.->|typed tools| minimization
    agents -.->|typed tools| regression

    diagnosis --> scoring
    lab --> scoring
    pub --> training
    lab -->|development runs| training
    training -->|DiagnosisModel| diagnosis
```

Counterfactual and minimization request new runs through the same execution loop. A
counterfactual intervenes on a suspected mechanism through a public `Intervention`,
which names components (brake actuation, distance sensing, relative speed sensing),
never faults. The execution layer turns a configured fault on a restored component off
without saying whether there was one. The run's outcome is the only evidence the
requester gets (see [faults.md](faults.md#component-interventions)). The blind engine calls
`CounterfactualSimulator.run(scenario, intervention, run_id)` and receives an `ObservedRun`:
public telemetry, verdict and failure signature. `faults.counterfactual.HiddenRunSimulator`
implements it and keeps the hidden setup and the true metrics to itself (see
[counterfactual.md](counterfactual.md)). Minimization uses the same simulator with an empty
intervention and changes only the scenario; `faults.minimization` runs and stores it (see
[minimization.md](minimization.md)).

## One control step

```mermaid
sequenceDiagram
    participant B as SimulationBackend
    participant O as ObservationProcessor
    participant F as FaultInjector
    participant C as DrivingController
    participant R as TelemetryRecorder

    B->>O: WorldState (true)
    O->>F: ideal VehicleObservation
    F->>C: VehicleObservation (possibly faulty)
    C->>F: ControllerAction (commanded)
    F->>B: ControllerAction (possibly delayed)
    Note over R: public: ego motion, observation, command
    Note over R: private: WorldState
    B->>R: WorldState
    C->>R: TelemetrySample
```

## Safety evaluation flow

After the run, the loop returns three records:

- the public `SimulationResult`;
- the private `GroundTruthTrace`;
- the private `SignalTrace`.

The evaluation then proceeds in three steps:

1. `build_telemetry` cross-checks the three records and merges them into one
   `TelemetryTable` row per control step. The table holds the target (nearest vehicle in
   the ego's path, from true geometry), bumper-to-bumper clearance, true and observed
   signals, controller state and events.
2. `SafetyEvaluator.evaluate` checks the table for missing or irregular data. It then
   computes the metrics, judges each requirement SATISFIED, VIOLATED or UNDETERMINED, and
   sets the verdict PASS, FAIL or INVALID.
3. For a failed run, `failure_signature` derives the public `FailureSignature`: failure
   mode, affected actor and event pattern, with no true distance or speed.

```mermaid
flowchart LR
    res[SimulationResult] --> build[build_telemetry]
    tr[GroundTruthTrace] --> build
    sigs[SignalTrace] --> build
    build -->|TelemetryTable| eval[SafetyEvaluator]
    req[SafetyRequirement list] --> eval
    cfg[SafetyEvaluationConfig] --> eval
    eval -->|SafetyEvaluation| fs[failure_signature]
    fs -->|FailureSignature| blind[blind side]
    build -. inconsistent .-> inv[INVALID]
```

Definitions and thresholds are in [safety_metrics.md](safety_metrics.md).

## Data stores

From Phase 7 runs are kept in an experiment store, by default `data/store`
(git-ignored). It has two halves that never share a file:

```
<store>/public/          catalog.duckdb, telemetry/<run_id>.parquet, manifests/
<store>/ground_truth/    ground_truth.duckdb, telemetry/, traces/, signals/ (Parquet), manifests/
```

The public catalog holds scenarios, base scenarios, runs (provenance, execution
status, verdict), failure signatures, dataset manifests and partitions, investigations
and counterfactual experiments. The ground-truth catalog holds fault labels, safety
evaluations with requirement results, run records with trace digests, and the recipe,
plan and pairs of every dataset. Tables, files, the commit protocol and measured
sizes are in [datasets.md](datasets.md).

## Dependency rules

- `config` and `hashing` depend on no other subpackage.
- `schemas` depends only on `hashing`.
- `ground_truth` depends on `schemas` and `hashing`. The reverse is forbidden.
- `schemas`, `scenarios`, `interfaces.blind`, `simulation.controllers`, `control`,
  the public half of `storage` (`public`, `catalog`, `columns`, `layout`, `parquet`),
  `ml` (all modules except `ml.assisted`), `diagnosis`, `counterfactual`,
  `minimization`, `regression`, `agents` and `dashboard` must not import `ground_truth`
  or `faults`. The blind `ml` modules also must not import, even indirectly,
  `ml.assisted`, `storage.private`, `safety`, `telemetry`, `datasets` or `cli`.
- `ml.assisted` reads true kinematics through `storage.private` and the safety metrics,
  like `safety`, and never opens labels or the fault-layer signals (ideal distance,
  ideal relative velocity, applied acceleration). Its features are not diagnosis
  inputs.
- Fault labels (`ground_truth.faults`, `faults`, or the `ground_truth` package root,
  which re-exports them) are imported only by `ground_truth`, `faults`,
  `interfaces.execution`, `storage.private`, `datasets`, `training`, `benchmarks`, `cli` and
  `data_dictionary`. `safety` and `telemetry` read true kinematics from
  `ground_truth.reference`, `.telemetry` and `.evaluation` but are not on the list, and
  import no ML or LLM library.
- `agents` calls the engines through its typed tools only. It imports no module that could run
  code, a command or a free query; the boundary test checks this.

`tests/integration/test_boundary.py` enforces the fourth and fifth rules in three ways:

- it parses the imports of every file in the blind packages;
- it checks in a fresh interpreter that importing the public packages loads neither
  `ground_truth` nor `faults`;
- it lists every module that imports fault labels and compares the list with the
  allowlist.

## Adding CARLA

The diagnosis engine is insulated from the simulator by the `SimulationBackend`
interface and the schemas around it. Supporting CARLA means writing one new class:

| Step | What the CARLA adapter does | What stays unchanged |
|---|---|---|
| `reset(scenario)` | Connects to the CARLA server, sets synchronous mode with `fixed_delta_seconds = time_step_s`, seeds the traffic manager, picks a straight multi-lane road section, spawns the ego and the actors at the positions, lanes and speeds of the `ScenarioConfig`, and schedules the scripted events. | `ScenarioConfig` and its hash |
| `step(action)` | Converts `acceleration_mps2` and `steering_angle_rad` to throttle, brake and steer, ticks the world for one control period, and reads back actor transforms and velocities. | `ControllerAction` |
| Return value | Projects CARLA's world coordinates onto the road to fill `WorldState`: position along the road, lateral offset, lane index, speed, acceleration, collision flag from a collision sensor. | `WorldState` |

Everything after the backend consumes only `WorldState` and the public schemas, so
none of it changes:

- The `ObservationProcessor`, `FaultInjector`, `DrivingController` and
  `TelemetryRecorder` receive the same types as with HighwayEnv.
- The safety oracle reads the telemetry table built from `GroundTruthTrace`, which has
  the same shape. Vehicle sizes come from the scenario, not from the simulator.
- The diagnosis engine reads `SimulationResult` and `FailureSignature`. These contain
  no simulator type and no simulator-specific unit or frame. The only trace of the
  backend is the `backend_name` and `backend_version` strings in the metadata.
- Counterfactuals, minimization and regression tests operate on `ScenarioConfig`, which
  the CARLA adapter accepts as is.

What the interface does not hide, and what a CARLA backend would have to deal with:

- **Different dynamics.** CARLA has a full vehicle model. The same scenario and
  controller will produce different trajectories and possibly different failures, so
  results are comparable within one backend only. ML models trained on HighwayEnv data
  should be retrained or at least re-evaluated.
- **Command mapping.** Turning an acceleration command into throttle and brake needs a
  small low-level controller inside the adapter, and its lag is part of the backend's behaviour.
- **Road geometry.** The schemas assume a straight, flat, multi-lane road. CARLA maps
  with curves would need a road-aligned projection, which the lane and position fields
  can hold, but junctions cannot be expressed.
- **Observation richness.** The current `VehicleObservation` is an object-level summary
  of the lead vehicle. Camera or lidar faults would need new observation models and a
  schema version increase.
- **Determinism.** CARLA is repeatable only in synchronous mode with fixed seeds, and
  not always bit-for-bit.

This path is designed but not built or tested; see the roadmap.

## Finding lifecycle

```mermaid
stateDiagram-v2
    [*] --> Hypothesis: proposed by diagnosis
    Hypothesis --> Supported: counterfactual removes the failure
    Hypothesis --> NotSupported: repair has no effect, or the scenario fails anyway
    Hypothesis --> Inconclusive: partial effect, unusable run or not tested
    Supported --> [*]
    NotSupported --> [*]
    Inconclusive --> [*]
```

"Supported" means a supported contributing factor in this simulator, under the tested
conditions. It is not a claim of a unique root cause.
