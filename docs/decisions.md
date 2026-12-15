# Architecture decisions

Decisions are recorded here in order. A decision is not edited after it is accepted; a
later decision supersedes it and says so.

Template:

```
## ADR-NNN: Title
Date: YYYY-MM-DD. Status: Proposed | Accepted | Superseded by ADR-NNN.
Context: what forces the decision.
Decision: what was chosen.
Consequences: what follows, including the costs.
```

## ADR-001: uv, Python 3.11 and a src layout

Date: 2026-12-15. Status: Accepted.

Context: The project needs locked, repeatable environments and an importable package
that tests exercise as installed.

Decision: Manage the project with uv and commit `uv.lock`. Pin Python to 3.11
(`requires-python = ">=3.11,<3.12"`). Use a src layout with the package `autotrace_ai`.

Consequences: One command (`uv sync`) rebuilds the environment. Tests cannot
accidentally import from the working directory. Other Python versions are unsupported
until they are tested and the pin is widened by a new decision.

## ADR-002: Dependencies are added in the phase that needs them

Date: 2026-12-15. Status: Accepted.

Context: The full stack is large (HighwayEnv, DuckDB, scikit-learn, LangGraph,
Streamlit, optionally PyTorch). Installing it all at once slows CI and hides which
module needs what.

Decision: Phase 0 installs only Pydantic and PyYAML at runtime, and Pytest, Ruff, mypy
and type stubs for development. Each later phase adds its own dependencies, as listed
in the roadmap.

Consequences: The lock file changes in most phases. PyTorch stays out of the default
install and will be an optional extra.

## ADR-003: Strict, immutable Pydantic configuration with a canonical hash

Date: 2026-12-15. Status: Accepted.

Context: Runs must be identified by the configuration that produced them, and a
mistyped key must not be silently ignored.

Decision: Configuration models are frozen and forbid unknown keys. The configuration
hash is the SHA-256 of the JSON dump with sorted keys and compact separators. Paths
are serialized with forward slashes.

Consequences: The hash is independent of key order and operating system. Any change to
a default value or a new field changes the hash of every configuration, which is
intended: such runs are not comparable without checking. Output paths are part of the
hash for now; if that proves too strict, a later decision can exclude them.

## ADR-004: Ground truth is separated from observable data in code and storage

Date: 2026-12-15. Status: Accepted.

Context: The diagnosis is only meaningful if it cannot see the injected fault. A
convention alone is easy to break by accident.

Decision: Telemetry has two channels written to separate Parquet files. Fault labels
and fault parameters exist only in the ground-truth channel. Blind subpackages
(`diagnosis`, `counterfactual`, `minimization`, `regression`, `agents`, `dashboard`)
must not import `faults` or read the ground-truth store. Scoring against ground truth
is a separate offline step. An automated import check will enforce this no later than
Phase 5.

Consequences: Some data is stored twice, for example true and perceived object states.
Evaluation code needs its own entry point. The boundary can be tested.

## ADR-005: Safety metrics and verdicts are deterministic and LLM-free

Date: 2026-12-15. Status: Accepted.

Context: Safety numbers must be repeatable and auditable. LLM output is neither.

Decision: The `safety` package and the counterfactual verdict rule are pure,
deterministic code with no ML or LLM dependency. The agent obtains these values through
tools and cannot alter them. The workflow must also run with a deterministic policy in
place of the LLM.

Consequences: Tests and CI need no API key. The agent adds orchestration and
explanation, not measurement.

## ADR-006: Findings carry one of three statuses

Date: 2026-12-15. Status: Accepted.

Context: Calling an ML output a "root cause" overstates what a correlational method in
a simulator can show.

Decision: Every finding is a hypothesis, a supported contributing factor or
inconclusive. Only counterfactual evidence moves a hypothesis to supported.

Consequences: Reports and the dashboard must display the status. Some failures will end
as inconclusive, and that is reported as such.

## ADR-007: SI units internally

Date: 2026-12-15. Status: Accepted.

Context: Mixed units (km/h and m/s, degrees and radians) are a common source of silent errors.

Decision: All internal quantities are SI. Conversion happens only at input and output
boundaries. Names carry a unit suffix where the unit is not obvious.

Consequences: Display code converts for readability, for example to km/h.

## ADR-008: Ruff for lint and format, mypy in strict mode

Date: 2026-12-15. Status: Accepted.

Context: The task calls for Ruff and basic type checking.

Decision: Ruff handles linting and formatting, with Google-style docstring rules
enabled for `src`. mypy runs in strict mode with the Pydantic plugin over `src` and `tests`.

Consequences: Strict typing costs some effort when untyped third-party libraries
arrive; per-module overrides will be recorded here when needed.
