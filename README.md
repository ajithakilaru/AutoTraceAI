# AutoTrace AI

**An agentic, ML-driven failure diagnosis and counterfactual validation framework for autonomous driving systems.**

AutoTrace AI runs autonomous driving simulations, records telemetry, finds failure
patterns with machine learning, tests candidate failure mechanisms by counterfactual
re-simulation, shrinks failing scenarios to minimal reproducers and turns them into
regression tests.

> **Status: Phases 1 to 14 are implemented and evaluated; a tagged release remains. See the [validation report](docs/validation_report.md).** The repository contains:
>
> - the project foundation, the validated data schemas and the component interfaces;
> - a HighwayEnv simulation backend and a simulation-only ACC/AEB controller;
> - scenario builders and synthetic fault injection, with paired nominal and faulty runs;
> - telemetry recording and a deterministic safety oracle that judges each run PASS,
>   FAIL or INVALID.
>
> Telemetry storage and feature engineering are implemented. An unsupervised
> clustering benchmark compares K-Means and HDBSCAN over restricted and
> simulator-assisted features, and failed runs get a ranked list of failure
> hypotheses, which counterfactual simulation can support or reject. Failing scenarios
> can be minimized and turned into regression tests. An agent runs these steps on request and
> cites its evidence, and a local dashboard shows and starts all of this. See the [roadmap](docs/roadmap.md).

> **Simulation only.** The controllers in this project exist to produce interesting
> failures in a simulator. They are not production driving software and must not be
> used on a vehicle.

## Pipeline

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
ground-truth store. The model is trained on the labels of development runs only; the labels
of all other runs are used only to score the diagnosis afterwards.

## What exists today

- **Scenario schemas** for emergency braking, cut-in and stop-and-go, with validation of
  units, physical ranges, timing and actor references. Examples: [configs/scenarios](configs/scenarios).
- **Fault schemas** for nominal operation, braking response delay, distance observation
  bias and relative velocity observation delay. Examples: [configs/faults](configs/faults).
- **Deterministic scenario hashing**, independent of key order and operating system.
- **Six component interfaces**, including a simulator-independent `SimulationBackend`,
  so a second simulator such as CARLA can be added without touching the diagnosis.
- **An enforced boundary** between public data and hidden ground truth.
- **A HighwayEnv simulation backend** with fixed physics and control rates, scripted
  traffic, headless execution and optional rendering, and an `autotrace-ai simulate`
  command. See [docs/simulation.md](docs/simulation.md).
- **A simulation-only ACC/AEB controller** as the system under test: adaptive cruise
  control, an emergency braking supervisor that overrides it, jerk limits, explicit
  states, and a nominal tuning `v1_clean`. Its state and requests are recorded in the
  telemetry. See [docs/controllers.md](docs/controllers.md).
- **Scenario builders** for emergency braking, cut-in and stop-and-go with scheduled
  actor behaviour, optional seeded background traffic and feasibility checks of the
  initial placement. See [docs/simulation.md](docs/simulation.md).
- **Synthetic fault injection** as a research construct: a braking response delay,
  a distance observation bias and a relative velocity observation delay, each with a
  configurable severity and onset, time-indexed delay buffers, and per-component
  interventions that restore nominal behaviour for later counterfactual tests. The
  injected fault stays in the execution layer; every run records both the true and the
  controller-observed signals. A fault being active is not a failure: some faulty runs
  stay safe, and one sample scenario collides without any fault. See
  [docs/faults.md](docs/faults.md).
- **Telemetry recording and a deterministic safety oracle**, with no ML and no LLM.
  - **Signals.** A 10 Hz telemetry table holds true and observed distance and relative
    velocity, requested and actual acceleration, controller state, AEB activation,
    collisions and scenario events.
  - **Metrics.** Bumper-to-bumper clearance, TTC with defined handling of non-closing,
    stationary and lateral cases, time headway, brake response time, deceleration,
    jerk and time below the critical TTC.
  - **Judgement.** Configurable requirements and a PASS / FAIL / INVALID verdict, in
    which missing data never passes.
  - **Output.** Failure signatures and trace plots.

  All thresholds are documented research assumptions. See
  [docs/safety_metrics.md](docs/safety_metrics.md).
- **An experiment store and synthetic datasets.** DuckDB catalogs and Parquet files,
  with public diagnostic data and benchmark ground truth in separate halves.
  Scenarios are sampled by Latin hypercube or constrained random sampling. Datasets
  hold nominal and faulty runs paired by scenario and seed, with development,
  validation and held-out evaluation partitions grouped by base scenario. Generation
  is resumable and never simulates a stored run twice. A 108-run initial dataset was
  generated and validated (33 FAIL, 75 PASS, 0 invalid, 58 s); a small sample store is
  committed in [datasets/sample](datasets/sample). See
  [docs/datasets.md](docs/datasets.md).
- **Exploratory analysis and feature engineering** over a 1,998-run dataset. Run
  signals, event-aligned windows around the scenario's braking or cut-in event, and
  versioned feature tables in two sets: 33 restricted features from
  controller-accessible signals, the input of blind diagnosis, and 12
  simulator-assisted features from true kinematics. Fault labels, injected values and
  restoration settings are excluded and the exclusion is tested; imputation and scaling
  are fitted on development data only. Three executed notebooks in
  [notebooks](notebooks) report the findings. See [docs/features.md](docs/features.md)
  and the [feature catalog](docs/feature_catalog.md).
- **Unsupervised failure clustering benchmark** over held-out failed runs. K-Means
  and scikit-learn HDBSCAN are selected from development and validation failures,
  then evaluated with hidden fault labels only by the benchmark evaluator. The
  report compares restricted and simulator-assisted features and includes PCA
  scatter plots, cluster profiles and representative telemetry. See
  [benchmarks/clustering_results.md](benchmarks/clustering_results.md).
- **Ranked failure diagnosis.** Each failed run gets four candidate mechanisms in order,
  each marked as a hypothesis, from a classifier trained on development labels and from a
  label-free baseline. Held-out results, with their weak spots, are in
  [benchmarks/diagnosis_results.md](benchmarks/diagnosis_results.md).
- **Counterfactual investigation.** `autotrace-ai investigate` reproduces a failure, repairs
  one component at a time in the unchanged scenario, and reports each hypothesis as
  supported, not supported or inconclusive, without knowing what was injected. See
  [docs/counterfactual.md](docs/counterfactual.md) and the
  [demonstration](docs/counterfactual_demo.md).
- **Strategy benchmark: can ML choose the next test?** On 435 fresh failures a learned
  order needs 1.83 simulations per failure, the best engineering rule 2.13 and random
  order 3.03. On scenario types it was not trained on, it loses to a simple rule, and its
  training is repaid only after thousands of failures. See
  [docs/strategy_benchmark.md](docs/strategy_benchmark.md).
- **Scenario minimization.** `autotrace-ai minimize` removes traffic, events and configuration
  by delta debugging while the same requirements are violated with the same vehicle after the
  same event. In the demonstration a scenario with 9 traffic vehicles shrinks to 1, and one
  with 8 to the 2 that the failure needs. See [docs/minimization.md](docs/minimization.md) and
  the [demonstration](docs/minimization_demo.md).
- **Regression tests.** `autotrace-ai regression` exports a minimized failure as a
  version-controlled definition and compares two versions of the driving software. Three cases
  reproduce intentional defects in the 1.1 versions and pass with 1.2; six nominal scenarios
  still pass. GitHub Actions run the suite on Linux and Windows. This is not a safety
  validation. See [docs/regression.md](docs/regression.md).
- **An investigation agent.** `autotrace-ai agent ask` runs a LangGraph workflow over the
  engines above. It works with fixed rules or a language model through OpenRouter. Code checks
  every finding against cited runs and metrics, and expensive experiments need approval. It
  never sees injected faults. No language model has been evaluated yet. See
  [docs/agent.md](docs/agent.md) and the [demonstration](docs/agent_demo.md).
- **An engineering dashboard.** Eleven Streamlit pages to edit and run scenarios, replay them,
  explore failures, test repairs, minimize, compare software versions and ask the agent. See
  [Launch the dashboard](#launch-the-dashboard).

```bash
uv run autotrace-ai simulate configs/scenarios/emergency_braking.json --plot data/plots/emergency_braking.png
uv run autotrace-ai simulate configs/scenarios/cut_in.json --gif data/demo/cut_in.gif
uv run autotrace-ai compare configs/scenarios/stop_and_go.json --fault configs/faults/distance_observation_bias.json --plot data/plots/F02_stop_and_go.png
uv run autotrace-ai evaluate configs/scenarios/cut_in_close.json --plot data/plots/cut_in_close.png
uv run python examples/safety_metrics_report.py
uv run autotrace-ai generate-dataset configs/datasets/initial_v1.json
uv run autotrace-ai dataset-summary --validate --deep
uv run autotrace-ai extract-features --dataset initial_v1 --assisted
uv run autotrace-ai cluster --store data/store --dataset large_v1 --feature-set both --method both
uv run autotrace-ai investigate configs/scenarios/stop_and_go.json --fault configs/faults/distance_observation_bias.json
uv run autotrace-ai minimize configs/scenarios/stop_and_go_traffic.json --fault configs/faults/distance_observation_bias.json
uv run autotrace-ai regression run
uv run autotrace-ai train-diagnosis --dataset large_v1
uv run autotrace-ai diagnose --dataset large_v1
uv run autotrace-ai score-diagnosis --dataset large_v1
uv run autotrace-ai strategy-benchmark --dataset large_v1 --workers 3
uv run --extra cpu autotrace-ai autoencoder --dataset large_v1
```

![Emergency braking with v1_clean: speed, gap, acceleration and controller state](docs/images/controllers/emergency_braking.png)

![Stop-and-go, nominal run against a +8 m distance observation bias](docs/images/faults/F02_stop_and_go.png)

![Close cut-in judged FAIL without any fault: TTC below 1.5 s from 5.30 s, collision at 6.05 s](docs/images/safety/cut_in_close.png)

![Fail rate by scenario type and fault class in the 1,998-run dataset](docs/figures/eda/fail_rate_heatmap.png)

```python
from pathlib import Path
from autotrace_ai.schemas import load_scenario

scenario = load_scenario(Path("configs/scenarios/emergency_braking.json"))
print(scenario.scenario_type, scenario.scenario_hash())
```

## Try it

```bash
uv sync --locked --no-dev
uv run --no-sync autotrace-ai quick-demo     # the complete workflow, offline, about a minute
docker compose run --rm demo                 # the same in a container without network
```

It judges a faulty run, ranks hypotheses, tests them by simulation, minimizes a failure, turns it
into a regression case, checks the corrected version and asks the agent. No key is needed. See
[docs/deployment.md](docs/deployment.md).

## Getting started

Requires [uv](https://docs.astral.sh/uv/). uv installs Python 3.11 itself if needed.

```bash
uv sync                 # create .venv and install locked dependencies
uv sync --extra cpu     # the same plus PyTorch; without it the autoencoder tests are skipped
uv run pytest           # tests
uv run pytest tests/unit   # only the fast ones; also tests/integration, tests/regression
uv run ruff check .     # lint
uv run ruff format .    # format
uv run mypy             # type check
uv run pytest --cov     # tests with coverage, as in CI
uv run python -m autotrace_ai.data_dictionary   # regenerate docs/data_dictionary.md
```

### Launch the dashboard

```bash
uv sync
uv run autotrace-ai dashboard
```

It opens at <http://127.0.0.1:8501>; stop it with Ctrl+C. Use `--port` for another port and
`--no-browser` to open the address yourself. It works right after cloning, with 18 committed
sample runs that are labelled as sample data. No API key is needed.

To try it, select run `r08446d99f3c43f7dd5cd` in the **Counterfactual Lab** and press
**Run counterfactuals**. The full walkthrough, the rules and the limits are in
[docs/dashboard.md](docs/dashboard.md).

![Dashboard overview with the sample data](docs/images/dashboard/overview.png)

![AI Investigator: findings with their evidence, chosen by fixed rules](docs/images/dashboard/ai_investigator.png)

## Repository layout

```
configs/            project settings, example scenarios, controller tunings, faults,
                    safety evaluation settings and dataset recipes
datasets/sample/    a small committed experiment store (18 runs)
docs/               requirements, architecture, simulation, controllers, faults, safety
                    metrics, datasets, features, roadmap, limitations, decisions
examples/           runnable examples
regression/cases/   regression test definitions, failure and nominal
notebooks/          executed exploratory notebooks (dataset, failures, features)
src/autotrace_ai/   the package, one subpackage per responsibility
tests/              pytest suite: unit/, integration/ and regression/
```

## Documentation

- [Requirements](docs/requirements.md): numbered requirements with acceptance criteria
- [Architecture](docs/architecture.md): modules, interfaces, diagrams and the CARLA path
- [Data dictionary](docs/data_dictionary.md): every schema field with unit and range
- [Simulation](docs/simulation.md): HighwayEnv backend, timing, model limits, demo commands
- [Controllers](docs/controllers.md): ACC/AEB equations, states, parameters, results and plots
- [Faults](docs/faults.md): synthetic fault mechanisms, buffers, interventions and observed outcomes
- [Safety metrics](docs/safety_metrics.md): telemetry signals, metric definitions, verdict rules, thresholds and measured results
- [Datasets](docs/datasets.md): experiment store schema, dataset generation, partitions, measured results and storage estimates
- [Features](docs/features.md): feature sets, exclusions, event windows, versioning, dataset findings and data-quality limits
- [Feature catalog](docs/feature_catalog.md): every feature with unit, interpretation and availability outside simulation
- [Counterfactual investigation](docs/counterfactual.md): method, evidence rules and limits
- [Scenario minimization](docs/minimization.md): the failure predicate, reduction rules and claims
- [Regression tests and CI](docs/regression.md): versions, cases, outcomes and GitHub Actions
- [Investigation agent](docs/agent.md): workflow, tools, evidence check, limits and evaluation
- [Dashboard](docs/dashboard.md): launch, pages, demonstration, rules and limits
- [Deployment](docs/deployment.md): local installation, container, quick demo, release evaluation
- [Validation report](docs/validation_report.md): test and benchmark results, open issues, readiness
- [Traceability](docs/traceability.md): requirement to code to tests
- [Third-party licences](docs/third_party_licenses.md): runtime packages
- [Roadmap](docs/roadmap.md): development phases and their status
- [Limitations](docs/limitations.md): simulation assumptions and research limits
- [Decisions](docs/decisions.md): architecture decision records

## Technology

Python 3.11, uv, Pydantic, HighwayEnv, Gymnasium, NumPy, Pillow, matplotlib, DuckDB,
Apache Arrow and Parquet, pandas, scikit-learn, LangGraph, Streamlit, Plotly, Jupyter notebooks, Pytest, Ruff and
mypy today. Optional CPU PyTorch is available through the `cpu` extra for telemetry
autoencoder research.

## License

Copyright 2026 Ajitha. Licensed under the [Apache License, Version 2.0](LICENSE). The runtime
packages have their own licences; see [Third-party licences](docs/third_party_licenses.md).
