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
uv run pytest              # tests
uv run ruff check .        # lint
uv run ruff format .       # format (use --check to verify only)
uv run mypy                # strict type check of src and tests
uv add <pkg>               # add a runtime dependency
uv add --dev <pkg>         # add a development dependency
```

The development machine is Windows 10 with PowerShell; CI also runs on Linux. Code must
work on both: use `pathlib`, pass `encoding="utf-8"` when reading or writing text, and
never hard-code path separators.

## Layout

- `src/autotrace_ai/`: the package. One subpackage per responsibility; the map is in
  `docs/architecture.md`.
- `configs/`: YAML configuration, validated by `autotrace_ai.config`.
- `tests/`: pytest suite.
- `docs/`: requirements, architecture, roadmap, limitations, decisions.
- `data/`: run outputs. Git-ignored; never commit it.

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
  boundaries, and put the unit in the name where it is not obvious (`speed_mps`).

### Reproducibility

- Every run must be reproducible from its seed, configuration hash and dependency
  versions. Record all three with each run.
- Take randomness only from generators seeded from the run seed. Never use global or
  unseeded random state.

### Ground truth and blind diagnosis

- Separate simulation ground truth from diagnostic and ML inputs, in code and in storage.
- Never expose injected fault labels or hidden fault configurations to blind diagnosis
  algorithms. Ground truth is used only to score a diagnosis after it has been made.
- Diagnosis, ML feature and agent code must not import from `autotrace_ai.faults` or
  read the ground-truth store.

### Safety and claims

- Keep safety calculations deterministic and independent of LLMs. An LLM may plan,
  call tools and summarise; it never computes or overrides a safety metric.
- Label every finding as one of: **hypothesis**, **supported contributing factor**, or
  **inconclusive**. Only counterfactual evidence promotes a hypothesis to a supported
  contributing factor. Do not write "root cause" for something that was not shown.
- Do not fabricate benchmark results. Report only numbers produced by code in this
  repository, with the command, seed and configuration hash that produced them.
- The controllers are simulation-only and must not be presented as production-ready
  driving software.
- Do not use proprietary automotive code or datasets.

### Completion

- Record assumptions and known limitations in `docs/limitations.md`.
- Record architecture decisions in `docs/decisions.md`.
- Execute tests, linting and type checking before reporting completion, and report the
  actual results, including failures.
- Update `docs/roadmap.md` and the affected documentation after each implementation phase.

## Git

Commit and push only when asked.
