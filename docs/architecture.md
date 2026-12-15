# Architecture

This document describes the target architecture. On 2026-12-15 only
`autotrace_ai.config` is implemented; the other subpackages are placeholders that
[roadmap.md](roadmap.md) fills in phase by phase.

## Principles

1. **Ground truth is walled off.** The simulator knows which fault was injected. The
   diagnosis must not. The two kinds of data go to separate stores, and blind
   components can reach only the observable one.
2. **Safety logic is deterministic.** Metrics, failure verdicts and counterfactual
   verdicts are plain functions of recorded data. No ML model and no LLM takes part.
3. **Evidence before claims.** ML produces hypotheses. A hypothesis becomes a supported
   contributing factor only when a counterfactual simulation backs it.
4. **Everything is reproducible.** A run is defined by its seed, configuration hash and
   dependency versions.
5. **The LLM orchestrates and explains.** It chooses which tool to call next and writes
   the summary. It produces no numbers.

## Module responsibilities

| Module | Responsibility | Phase |
|---|---|---|
| `config` | Validated configuration models, YAML loading, configuration hash. | 0 (done) |
| `simulation` | Run scenarios on HighwayEnv; simulation-only controllers; run manifest. | 1 |
| `telemetry` | Pydantic schemas and recorders for the observable and ground-truth channels. | 2 |
| `storage` | Parquet writing and reading; DuckDB queries over runs. | 2 |
| `safety` | Deterministic safety metrics and failure detection. | 3 |
| `faults` | Fault models and injection. Ground-truth side only. | 4 |
| `diagnosis` | Feature extraction and ML models over observable telemetry; ranked hypotheses. Separate evaluation entry point that may read ground truth. | 5 |
| `counterfactual` | Build and run single-factor counterfactuals; deterministic verdict rule. | 6 |
| `minimization` | Reduce a failing scenario to a minimal reproducer. | 7 |
| `regression` | Emit a pytest test and scenario file from a minimized scenario. | 8 |
| `agents` | LangGraph workflow and typed tools; deterministic fallback policy; reports. | 9 |
| `dashboard` | Streamlit and Plotly views over stored results. | 10 |

## Component view

```mermaid
flowchart TB
    subgraph GT["Ground-truth side (hidden from diagnosis)"]
        faults[faults]
        gtstore[("ground-truth store<br/>Parquet")]
    end

    subgraph EXEC["Execution"]
        config[config]
        simulation[simulation]
        telemetry[telemetry]
    end

    subgraph BLIND["Blind side (observable data only)"]
        obsstore[("observable store<br/>Parquet + DuckDB")]
        safety[safety]
        diagnosis[diagnosis]
        counterfactual[counterfactual]
        minimization[minimization]
        regression[regression]
        agents[agents]
        dashboard[dashboard]
    end

    evaluation["diagnosis evaluation<br/>(offline scoring)"]

    config --> simulation
    faults --> simulation
    simulation --> telemetry
    telemetry -->|observable channel| obsstore
    telemetry -->|ground-truth channel| gtstore

    obsstore --> safety
    obsstore --> diagnosis
    safety --> diagnosis
    diagnosis --> counterfactual
    counterfactual -->|re-run with one change| simulation
    counterfactual --> minimization
    minimization -->|re-run reduced scenario| simulation
    minimization --> regression

    agents -.->|typed tools| safety
    agents -.->|typed tools| diagnosis
    agents -.->|typed tools| counterfactual
    agents -.->|typed tools| minimization
    agents -.->|typed tools| regression
    obsstore --> dashboard

    diagnosis --> evaluation
    gtstore --> evaluation
```

The only arrow leaving the ground-truth store goes to offline evaluation, which scores
finished diagnoses and feeds nothing back into them.

## Data flow

```mermaid
sequenceDiagram
    participant U as User or agent
    participant S as simulation
    participant T as telemetry
    participant O as observable store
    participant G as ground-truth store
    participant M as safety
    participant D as diagnosis
    participant C as counterfactual
    participant Z as minimization
    participant R as regression

    U->>S: run(scenario, seed, config)
    S->>T: step records
    T->>O: observable telemetry + run manifest
    T->>G: true states, fault label and parameters
    U->>M: evaluate(run)
    M->>O: read
    M-->>U: metrics, failure verdict
    U->>D: diagnose(failed run)
    D->>O: read
    D-->>U: ranked hypotheses
    loop for each hypothesis
        U->>C: test(hypothesis)
        C->>S: re-run with one factor changed, same seed
        C->>M: evaluate(counterfactual run)
        C-->>U: supported, not supported or inconclusive
    end
    U->>Z: minimize(failing scenario)
    Z->>S: re-run candidates within budget
    Z-->>U: minimal reproducer
    U->>R: generate(minimal reproducer)
    R-->>U: pytest test + scenario file
```

## Data stores

Planned layout under `data/` (git-ignored):

```
data/runs/<run_id>/
    manifest.json         seed, config hash, dependency versions, schema version
    observable.parquet    readable by every component
    ground_truth.parquet  readable by simulation, faults and offline evaluation only
    metrics.parquet       output of the safety package
```

Keeping ground truth in its own file makes the boundary checkable: a blind component
that opens `ground_truth.parquet` is a bug that a test can catch.

## Dependency rules

- `config` depends on no other subpackage.
- `safety` depends only on `config`, `telemetry` and `storage`.
- `diagnosis`, `counterfactual`, `minimization`, `regression`, `agents` and `dashboard`
  must not import `faults` and must not read the ground-truth store.
- `counterfactual` and `minimization` change a scenario through the public scenario
  configuration, never by reaching into fault internals.
- `agents` calls other subpackages through typed tool functions only.

These rules will be enforced by an automated import check when the first blind
component is added (Phase 5 at the latest; see ADR-004 in [decisions.md](decisions.md)).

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
