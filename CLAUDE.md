# AutoTrace AI: project instructions

AutoTrace AI is an open-source portfolio project: an agentic, ML-driven failure
diagnosis and counterfactual validation framework for autonomous driving simulation.
It runs simulations, records telemetry, identifies failure patterns with ML, tests
candidate failure mechanisms by counterfactual simulation, minimizes failing scenarios
and generates regression tests.

Current phase and status: see `docs/roadmap.md`. Read it before starting work.

## Commands

```bash
uv sync                    # install locked dependencies
uv sync --extra cpu        # also install optional PyTorch; without it the autoencoder tests skip
uv run pytest              # tests; add tests/unit, tests/integration or tests/regression for a part
uv run ruff check .        # lint
uv run ruff format .       # format (use --check to verify only)
uv run mypy                # strict type check of src and tests
uv run python -m autotrace_ai.data_dictionary   # regenerate docs/data_dictionary.md
uv run autotrace-ai simulate configs/scenarios/cut_in.json   # headless run
uv run autotrace-ai simulate configs/scenarios/cut_in.json --plot data/plots/cut_in.png
uv run autotrace-ai compare configs/scenarios/stop_and_go.json --fault configs/faults/distance_observation_bias.json   # paired nominal/fault run
uv run python examples/fault_severity_sweep.py   # observed outcomes per fault severity
uv run autotrace-ai evaluate configs/scenarios/cut_in_close.json --plot data/plots/cut_in_close.png   # safety metrics and verdict
uv run python examples/safety_metrics_report.py   # measured metrics report (docs/safety_metrics.md)
uv run python -m tests.golden_runs   # regenerate golden run digests (deliberately only)
uv run autotrace-ai generate-dataset configs/datasets/initial_v1.json   # ~100-run dataset into data/store (resumable)
uv run autotrace-ai dataset-summary --validate --deep   # counts, distributions, runtime, integrity
uv run autotrace-ai extract-features --dataset large_v1 --assisted   # versioned feature tables (cached)
uv run autotrace-ai cluster --dataset large_v1   # clustering benchmark (benchmarks/clustering_results.md)
uv run --extra cpu autotrace-ai autoencoder --dataset large_v1   # needs the `cluster` results first
uv run autotrace-ai investigate configs/scenarios/stop_and_go.json --fault configs/faults/distance_observation_bias.json   # counterfactual investigation into data/investigations
uv run autotrace-ai investigate --store data/store --run <id>   # investigate a stored failed run (store is read-only)
uv run python examples/counterfactual_demo.py docs/counterfactual_demo.md   # regenerate the demonstration (a test compares it)
uv run autotrace-ai minimize configs/scenarios/stop_and_go_traffic.json --fault configs/faults/distance_observation_bias.json   # shrink a failing scenario into data/minimizations
uv run autotrace-ai regression run   # corrected version against regression/cases; exit code 3 = not satisfied
uv run autotrace-ai agent ask "Investigate run <id>" --store datasets/sample   # LangGraph agent, fixed rules; --mode llm needs .env (uv run --env-file .env)
uv run autotrace-ai quick-demo   # complete workflow on the sample data, offline, about a minute
uv run autotrace-ai release-benchmark   # benchmarks/release_results.md; hours; stored sections in data/release are reused
docker compose run --rm demo   # the quick demo in the CPU container without network (docs/deployment.md)
uv run autotrace-ai dashboard   # Streamlit dashboard on 127.0.0.1:8501; --port, --no-browser
uv run autotrace-ai agent evaluate   # benchmarks/agent_results.md; run `regression run` first
uv run python examples/agent_demo.py docs/agent_demo.md   # regenerate the demonstration (a test compares it)
uv run pytest --cov   # tests with coverage, as in CI
uv run python examples/minimization_demo.py docs/minimization_demo.md   # regenerate the demonstration (a test compares it)
uv run autotrace-ai train-diagnosis --dataset large_v1   # reads development labels only
uv run autotrace-ai diagnose --dataset large_v1   # blind; add --run <id> to print one run
uv run autotrace-ai score-diagnosis --dataset large_v1   # benchmarks/diagnosis_results.md
uv run autotrace-ai strategy-benchmark --dataset large_v1 --workers 3   # benchmarks/strategy_results.md; needs train-diagnosis
uv run python -m autotrace_ai.ml.catalog   # regenerate docs/feature_catalog.md
uv run python notebooks/run_notebooks.py   # re-execute the exploratory notebooks in place
uv add <pkg>               # add a runtime dependency
uv add --dev <pkg>         # add a development dependency
```

The development machine is Windows 10 with PowerShell; CI also runs on Linux. Code must
work on both: use `pathlib`, pass `encoding="utf-8"` when reading or writing text, and
never hard-code path separators.

## Layout

- `src/autotrace_ai/`: the package. One subpackage per responsibility; the map is in
  `docs/architecture.md`.
- `src/autotrace_ai/schemas/`: public domain models. `src/autotrace_ai/ground_truth/`:
  hidden models (fault configuration, true state). `src/autotrace_ai/interfaces/`:
  Protocols between components.
- `src/autotrace_ai/scenarios/`: scenario builders, background traffic and feasibility
  checks and parameter sampling (public). `src/autotrace_ai/faults/`: synthetic fault
  mechanisms, delay buffers, the injector and paired experiments (execution layer,
  reads ground truth).
- `src/autotrace_ai/storage/`: the experiment store. `public.py` and its helpers
  (`catalog`, `columns`, `layout`, `parquet`) are blind-readable; `private.py` holds
  labels, true kinematics, evaluations and plans. `src/autotrace_ai/datasets/`: dataset
  plans, partitions, resumable generation, validation and summaries (execution layer).
  Schema and protocol: `docs/datasets.md`. `datasets/analysis.py` joins runs with
  labels for the exploratory notebooks.
- `src/autotrace_ai/ml/`: feature engineering (`docs/features.md`). Blind, except
  `ml/assisted.py`, which computes simulator-assisted features from true kinematics and
  must never read labels or fault-layer signals. `ml/autoencoder.py` is blind too: it gets
  true-kinematics sequences only through a loader from `ml/assisted.py`. Changing a feature definition changes
  the specification hash; change `FEATURE_PIPELINE_VERSION` and regenerate
  `docs/feature_catalog.md` with it.
- `notebooks/`: executed exploratory notebooks, built on `src/autotrace_ai/ml/`; keep
  reusable code in the package, not in notebooks. Figures go to `docs/figures/eda/`.
  Notebook outputs must contain no local paths or user names.
- `src/autotrace_ai/telemetry/`: the telemetry table built from a run's records, run
  metadata and trace plots. `src/autotrace_ai/safety/`: the deterministic safety oracle
  (geometry, metrics, requirements, verdict, failure signatures). Both read true
  kinematics; neither may import fault labels.
- `src/autotrace_ai/diagnosis/`: blind ranking of failure hypotheses, by a stored model
  and by a label-free baseline. `src/autotrace_ai/training/`: trains that model on the
  labels of development failures. `training/interventions.py` learns from the outcomes of
  development investigations and reads no label.
- `src/autotrace_ai/counterfactual/`: the blind investigation engine
  (`docs/counterfactual.md`). It asks for runs through the `CounterfactualSimulator`
  protocol only. `src/autotrace_ai/faults/counterfactual.py` is the execution side that
  holds the hidden setup. The status rules live in `schemas/investigation.py`, whose
  models reject a status that does not follow from its evidence; keep it that way.
- `src/autotrace_ai/minimization/`: the blind scenario minimizer (`docs/minimization.md`),
  using the same protocol; `src/autotrace_ai/faults/minimization.py` is its execution side.
  The status rule lives in `schemas/minimization.py`: a claim of 1-minimality must follow
  from the recorded attempts. Never loosen the predicate to "it also fails".
- `src/autotrace_ai/systems/`: versions of the driving software (`configs/systems/`), three
  with an intentional defect. `src/autotrace_ai/regression/`: blind regression runner
  (`docs/regression.md`); `src/autotrace_ai/faults/regression.py` is its execution side.
  Definitions live in `regression/cases/`. Never edit one by hand or relax a requirement to
  make a version pass; export it again and say why.
- `src/autotrace_ai/agents/`: the blind LangGraph agent (`docs/agent.md`);
  `src/autotrace_ai/faults/agent.py` is its execution side. Every act goes through
  `agents/tools.py`, which enforces budget and approval itself. The claim check lives in
  `schemas/agent.py`; never loosen it to make a model's finding pass. Do not tune the keyword
  rules on `configs/agent/evaluation_paraphrases_v1.json`. Tests must not call a paid service;
  `tests/integration/test_agent_live.py` needs `AUTOTRACE_LIVE_LLM_TESTS=1`.
- `src/autotrace_ai/dashboard/`: the blind Streamlit pages (`docs/dashboard.md`). They reach the
  engines only through the `Workbench` protocol in `dashboard/services.py`;
  `src/autotrace_ai/faults/dashboard.py` is its execution side and `faults/dashboard_app.py` the
  entry point. Put no safety or diagnosis logic in a page. Start every experiment with
  `ui.launch`, which prevents duplicates and enforces approval. Hidden labels belong on
  `benchmarks/evaluation_page.py` only.
- `src/autotrace_ai/benchmarks/`: offline scoring against hidden fault labels. Its results
  derive from labels, so they are stored in the ground-truth half only. The strategy
  benchmark (ADR-047) keeps its hidden evidence in `data/strategy_benchmark`. Never tune a
  strategy on `strategy_test_v1`; a changed strategy needs a recipe with a new seed.
- `benchmarks/release.py` and `release_report.py` in the package: the release evaluation on
  `release_test_v1` (ADR-052). Never tune anything on that dataset; a changed method needs a
  recipe with a new seed. `faults/quick_demo.py`: the quick demo, built from ordinary commands.
- `configs/models/`: the committed diagnosis model. After a change of the feature definitions,
  train it again and copy it here; a test checks the match.
- `docs/traceability.md`: criterion to code to tests, checked by a test. Update it with every new
  or changed criterion, and never mark a gap as met.
- `configs/`: project settings (YAML) and example scenarios, controller tunings,
  faults (including severity variants) and safety evaluation settings and requirement
  sets (`configs/safety/`) and dataset recipes (`configs/datasets/`), all JSON. Every
  scenario file in `configs/scenarios` and every recipe in `configs/datasets` embeds
  `configs/controllers/v1_clean.json`; tests check they agree.
- `tests/`: pytest suite. `unit/`: no simulator, command, subprocess or stored dataset.
  `integration/`: uses at least one of them. `regression/`: compares behaviour with a
  committed reference (golden runs, sample dataset, regression cases). Shared helpers and
  `golden/` stay at the top level.
- `docs/`: requirements, architecture, simulation, controllers, faults, safety metrics,
  datasets, roadmap, limitations, decisions, data dictionary.
- `examples/`: runnable examples, checked by mypy and run by a test.
- `data/`: run outputs and the default experiment store `data/store`. Git-ignored;
  never commit it.
- `datasets/sample/`: the committed `sample_v1` store (18 runs). A test regenerates it
  and compares its dataset digest; regenerate it only deliberately and say so.

## Engineering rules

### Scope

- Implement only the currently requested phase. Do not start later phases early.
- Inspect existing functionality before modifying code.
- Do not overwrite working modules unnecessarily.
- Add a dependency only in the phase that first needs it.

### Code

- Write modular, typed, testable and documented Python. mypy runs in strict mode and
  public functions and classes have Google-style docstrings.
- Use SI units internally (m, s, m/s, m/s², rad, kg). Convert only at input and output
  boundaries. Every schema field that holds a physical quantity ends in a unit suffix
  (`_s`, `_m`, `_mps`, `_mps2`, `_rad`); a test enforces this.
- Every schema field has a description. After changing a schema, regenerate the data
  dictionary. If a golden scenario hash changes, update it deliberately and say so.
- The same holds for `tests/golden/simulation_runs.json`: if a change alters simulated
  behaviour, find out why, then regenerate it and say so. Never loosen the exact
  comparison into a tolerance.
- Components talk through the Protocols in `autotrace_ai.interfaces`. No simulator
  type or simulator-specific unit may appear in a schema or an interface.

### Reproducibility

- Every run must be reproducible from its scenario hash, which covers the seed, and its
  dependency versions. Record both with each run.
- Never use `math` or numpy trigonometry in code that feeds a simulated state: use
  `simulation/portable_math.py`, which gives the same bits on every platform (ADR-042).
- A change that alters simulated behaviour, even in the last digit, needs a package
  version bump, because equal run keys must mean equal runs (ADR-035).
- Take randomness only from generators seeded from the run seed. Never use global or
  unseeded random state.

### Ground truth and blind diagnosis

- Separate simulation ground truth from diagnostic and ML inputs, in code and in storage.
- Never expose injected fault labels or hidden fault configurations to blind diagnosis
  algorithms. Ground truth is used only to score a diagnosis after it has been made, with
  one exception: `training/` may read the fault labels of **development** runs to train the
  supervised diagnosis model (ADR-045). It must read them through
  `development_mechanisms`, which refuses any other partition. Validation and evaluation
  labels never influence a model, a setting or a feature; they only score stored
  diagnoses. Do not tune anything after looking at those scores.
- Code in `schemas`, `scenarios`, `interfaces/blind.py`, `simulation/controllers.py`,
  `control`, the public store (`storage/public.py`, `catalog.py`, `columns.py`,
  `layout.py`, `parquet.py`), `ml` (except `ml/assisted.py`), `diagnosis`,
  `counterfactual`, `minimization`,
  `regression`, `agents` and `dashboard` must not import `autotrace_ai.ground_truth` or
  `autotrace_ai.faults`, and must use absolute imports. Only the execution layer
  (`ground_truth`, `faults`, `interfaces/execution.py`, `storage/private.py`,
  `datasets`, `training`, `benchmarks`, `cli.py`) and `data_dictionary.py` may import fault labels. Blind code
  reads stored runs through `PublicStore` and never opens the `ground_truth/` half of
  a store. `tests/integration/test_boundary.py` enforces both; do not weaken that test.
- Synthetic faults are research constructs. A fault being active is not a failure:
  never mark a run as failed because a fault was injected.
- True distances and speeds are hidden too, not only fault labels. The blind side
  learns about a failure through `FailureSignature` only.

### Safety and claims

- Keep safety calculations deterministic and independent of LLMs. An LLM may plan,
  call tools and summarise; it never computes or overrides a safety metric.
- Missing or invalid metric values must never produce PASS: they make a requirement
  UNDETERMINED and the run INVALID (see `docs/safety_metrics.md`). Safety thresholds are
  project-specific research assumptions; document each one as such.
- Label every finding as one of: **hypothesis**, **supported contributing factor**,
  **not supported** or **inconclusive**. An easier environment never supports a component. Only counterfactual evidence promotes a hypothesis to a supported
  contributing factor. Do not write "root cause" for something that was not shown.
- Do not fabricate benchmark results. Report only numbers produced by code in this
  repository, with the command, seed and configuration hash that produced them.
- The controllers are simulation-only and must not be presented as production-ready
  driving software.
- Do not use proprietary automotive code or datasets.

### Simulation

- Obtain safety-relevant ground truth (positions, speeds, accelerations, collisions) from
  the simulator's vehicle state, never from reward values.
- Do not use randomly sampled actions except in installation smoke tests.
- Never substitute synthetic results when simulator execution fails: raise
  `SimulationError` with the original exception as cause.
- Keep the physics rate (`time_step_s`) and the control rate (`control_period_s`)
  distinct, and say which one a statement refers to. See `docs/simulation.md`.
- Within `src/`, only `simulation/highway_env_backend.py` may import HighwayEnv
  (`tests/integration/test_boundary.py` checks this). Changes to HighwayEnv's
  default behaviour are listed in `docs/simulation.md`; keep that list current.
- HighwayEnv is pinned below the next minor release. Raise the pin only by following
  "Upgrading HighwayEnv" in `docs/simulation.md`. When the adapter starts using another
  HighwayEnv internal, add it to `tests/integration/test_highway_env_contract.py`.
- Runs are headless by default. Never set `SDL_VIDEODRIVER=dummy`: HighwayEnv then
  renders blank images.

### Completion

- Record assumptions and known limitations in `docs/limitations.md`.
- Record architecture decisions in `docs/decisions.md`.
- Execute tests, linting and type checking before reporting completion, and report the
  actual results, including failures.
- Update `docs/roadmap.md` and the affected documentation after each implementation phase.

## Git

Commit and push only when asked.
