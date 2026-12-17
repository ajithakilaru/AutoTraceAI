# Architecture

This document describes the target architecture. On 2026-12-17 these exist:

- the configuration module, the domain schemas and the interfaces;
- the HighwayEnv simulation backend (see [simulation.md](simulation.md));
- the ACC/AEB controller (see [controllers.md](controllers.md));
- scenario builders, fault injection and paired runs (see [faults.md](faults.md)).

The recorder and safety interfaces have no implementation yet;
[roadmap.md](roadmap.md) fills them in phase by phase. Field-level detail is in the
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
| True kinematics | True state of every vehicle per step; true and perceived controller signals; safety metric values | `ground_truth.reference` | Execution loop, safety oracle |
| Fault labels | Fault type and parameters; experiment hash; intervention applied | `ground_truth.faults` | Execution layer (fault injection), offline scoring |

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
| `ground_truth` | Private models: fault configuration, experiment label, true state, safety results. | 2 (done) |
| `interfaces` | Protocols between components: `blind` and `execution`. | 2 (done) |
| `data_dictionary` | Generates `docs/data_dictionary.md` from the models. | 2 (done) |
| `simulation` | HighwayEnv backend adapter, ideal observation processor, open-loop test controller, run loop with fault layer, telemetry plots. | 3, 5 (done) |
| `control` | Simulation-only ACC/AEB controller: control laws, states, arbitration, limits. Blind. | 4 (done) |
| `scenarios` | Scenario builders, background traffic, feasibility checks. Public, blind. | 5 (done) |
| `faults` | Synthetic fault mechanisms, delay buffers, the fault injector, single and paired experiment runs. Execution layer. | 5 (done); campaigns 7 |
| `cli` | `autotrace-ai simulate` and `compare`. | 3, 4, 5 (done) |
| `telemetry` | Recorder implementations. | 6 |
| `storage` | Parquet writing and reading; DuckDB queries over runs. | 6 |
| `safety` | Safety oracle and failure signatures. | 7 |
| `diagnosis` | Features and ML models over public data; ranked hypotheses. | 8 |
| `counterfactual` | Single-factor counterfactuals; deterministic verdict rule. | 9 |
| `minimization` | Reduce a failing scenario to a minimal reproducer. | 10 |
| `regression` | Emit a pytest test and scenario file. | 11 |
| `agents` | LangGraph workflow and typed tools; deterministic fallback policy; reports. | 12 |
| `dashboard` | Streamlit and Plotly views over stored results. | 13 |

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
| `SafetyMetricEvaluator` | `interfaces.execution` | result, trace, `SafetyRequirement` list | `SafetyMetricResult` per requirement |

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
```

Counterfactual and minimization request new runs through the same execution loop. A
counterfactual intervenes on a suspected mechanism through a public `Intervention`,
which names components (brake actuation, distance sensing, relative speed sensing),
never faults. The execution layer turns a configured fault on a restored component off
without saying whether there was one. The run's outcome is the only evidence the
requester gets (see [faults.md](faults.md#component-interventions)). How the blind side
submits such a request and receives the public result is a design task of Phase 9.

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

After the run, the recorder returns a `SimulationResult` and a `GroundTruthTrace`. The
oracle turns them into `SafetyMetricResult` values and, for a failed run, a `FailureSignature`.

## Data stores

Planned layout under `data/` (git-ignored), from Phase 6:

```
data/runs/<run_id>/
    result.parquet         public: SimulationResult
    signature.json         public: FailureSignature, if the run failed
    reference.parquet      private: GroundTruthTrace and SafetyMetricResult
    signals.parquet        private: SignalTrace (true and perceived signals)
    label.json             private: ExperimentGroundTruth
```

## Dependency rules

- `config` and `hashing` depend on no other subpackage.
- `schemas` depends only on `hashing`.
- `ground_truth` depends on `schemas` and `hashing`. The reverse is forbidden.
- `schemas`, `scenarios`, `interfaces.blind`, `simulation.controllers`, `control`,
  `diagnosis`, `counterfactual`, `minimization`, `regression`, `agents` and `dashboard`
  must not import `ground_truth` or `faults`.
- Fault labels (`ground_truth.faults`, `faults`, or the `ground_truth` package root,
  which re-exports them) are imported only by `ground_truth`, `faults`,
  `interfaces.execution`, `cli` and `data_dictionary`. The future benchmark evaluator
  will be added to this list.
- `agents` calls other subpackages through typed tool functions only.

`tests/test_boundary.py` enforces the fourth and fifth rules in three ways:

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
- The safety oracle reads `GroundTruthTrace`, which has the same shape.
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
    Hypothesis --> NotSupported: counterfactual leaves the failure unchanged
    Hypothesis --> Inconclusive: mixed or insufficient evidence
    Supported --> [*]
    NotSupported --> [*]
    Inconclusive --> [*]
```

"Supported" means a supported contributing factor in this simulator, under the tested
conditions. It is not a claim of a unique root cause.
