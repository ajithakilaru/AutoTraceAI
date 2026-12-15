# AutoTrace AI

**An agentic, ML-driven failure diagnosis and counterfactual validation framework for autonomous driving systems.**

AutoTrace AI runs autonomous driving simulations, records telemetry, finds failure
patterns with machine learning, tests candidate failure mechanisms by counterfactual
re-simulation, shrinks failing scenarios to minimal reproducers and turns them into
regression tests.

> **Status: Phase 0 (foundation).** The repository contains the project skeleton,
> configuration handling, tooling and design documents. Simulation, ML, the agent
> workflow and the dashboard are not implemented yet, and there are no benchmark
> results. See the [roadmap](docs/roadmap.md).

> **Simulation only.** The controllers in this project exist to produce interesting
> failures in a simulator. They are not production driving software and must not be
> used on a vehicle.

## Planned pipeline

```mermaid
flowchart LR
    A[Simulate<br/>HighwayEnv] --> B[Record<br/>telemetry]
    B --> C[Detect failures<br/>deterministic safety metrics]
    C --> D[Diagnose<br/>ML on observable data]
    D --> E[Validate<br/>counterfactual simulation]
    E --> F[Minimize<br/>scenario]
    F --> G[Generate<br/>regression test]
```

A diagnosis is only a hypothesis until a counterfactual simulation supports it. The
diagnosis stage never sees which fault was injected; that label is kept in a separate
ground-truth store and is used only to score the diagnosis afterwards.

## Getting started

Requires [uv](https://docs.astral.sh/uv/). uv installs Python 3.11 itself if needed.

```bash
uv sync                 # create .venv and install locked dependencies
uv run pytest           # tests
uv run ruff check .     # lint
uv run ruff format .    # format
uv run mypy             # type check
```

## Repository layout

```
configs/            YAML configuration (default.yaml)
docs/               requirements, architecture, roadmap, limitations, decisions
src/autotrace_ai/   the package, one subpackage per responsibility
tests/              pytest suite
```

## Documentation

- [Requirements](docs/requirements.md): numbered requirements with acceptance criteria
- [Architecture](docs/architecture.md): modules, diagrams and data flow
- [Roadmap](docs/roadmap.md): development phases and their status
- [Limitations](docs/limitations.md): simulation assumptions and research limits
- [Decisions](docs/decisions.md): architecture decision records

## Technology

Python 3.11, uv, Pydantic, Pytest, Ruff and mypy today. Planned, phase by phase:
HighwayEnv and Gymnasium, NumPy, Pandas, SciPy, DuckDB and Parquet, scikit-learn,
LangGraph, Streamlit and Plotly, with PyTorch as an optional research extension.

## License

No license has been chosen yet. Until one is added, the code is not licensed for reuse.
