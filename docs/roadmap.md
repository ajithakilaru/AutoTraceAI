# Roadmap

One phase is implemented at a time. A phase is complete when its exit criteria are met,
lint, type check and tests pass, and this file and the affected documents are updated.

| Phase | Title | Status |
|---|---|---|
| 0 | Foundation | Complete (2026-12-15) |
| 1 | Simulation harness | Not started |
| 2 | Telemetry and storage | Not started |
| 3 | Deterministic safety metrics | Not started |
| 4 | Fault injection and campaigns | Not started |
| 5 | Blind ML diagnosis | Not started |
| 6 | Counterfactual validation | Not started |
| 7 | Scenario minimization | Not started |
| 8 | Regression test generation | Not started |
| 9 | Agentic orchestration | Not started |
| 10 | Dashboard | Not started |
| 11 | Evaluation and release | Not started |
| 12 | Optional: PyTorch research extension | Not started |

## Phase 0: Foundation

Project skeleton, tooling and design documents.

- uv project on Python 3.11, src-layout package `autotrace_ai` with placeholder subpackages.
- Configuration models, YAML loading and configuration hash (`autotrace_ai.config`).
- Pytest, Ruff and strict mypy configured; smoke tests; GitHub Actions workflow.
- `CLAUDE.md`, README and the documents in `docs/`.

Exit criteria: lint, format check, type check and tests pass locally. Met.

Open items carried forward:

- The GitHub Actions workflow has not run yet, because the repository has not been pushed.
- No license has been chosen.

## Phase 1: Simulation harness

Requirements: FR-01, FR-02. New dependencies: `highway-env`, `gymnasium`, `numpy`.

- Scenario configuration models in SI units.
- Seeded runner around HighwayEnv.
- Simulation-only longitudinal and lateral controllers behind one interface.
- Run manifest: seed, configuration hash, dependency versions.

Exit criteria: the same seed and configuration give identical trajectories in a test.

## Phase 2: Telemetry and storage

Requirements: FR-03, FR-04. New dependencies: `pandas`, `pyarrow`, `duckdb`.

- Versioned telemetry schemas with separate observable and ground-truth channels.
- Parquet writer and reader; DuckDB queries across runs.

Exit criteria: a round-trip test passes; observable and ground truth are in separate files.

## Phase 3: Deterministic safety metrics

Requirements: FR-05. New dependencies: `scipy` if needed.

- Time-to-collision, time headway, minimum distance, collision, lane departure.
- Threshold-based failure detection.

Exit criteria: every metric has unit tests with hand-calculated expected values.

## Phase 4: Fault injection and campaigns

Requirements: FR-06.

- Fault models for sensing and actuation, configured per run.
- Campaign runner that sweeps scenarios, seeds and faults to build a dataset.

Exit criteria: fault labels appear only in the ground-truth store; a no-fault run is
unchanged by the injection layer.

## Phase 5: Blind ML diagnosis

Requirements: FR-07, NFR-02. New dependencies: `scikit-learn`.

- Feature extraction from observable telemetry.
- Anomaly detection, clustering of failures and classification of candidate mechanisms.
- Offline evaluation against ground truth on held-out runs.
- Automated import check that enforces the ground-truth boundary.

Exit criteria: the boundary check runs in CI; evaluation metrics are produced by a
documented command.

## Phase 6: Counterfactual validation

Requirements: FR-08.

- Single-factor counterfactual scenario construction.
- Deterministic verdict rule: supported, not supported, inconclusive.

Exit criteria: for a known injected fault, the matching counterfactual is judged
supported and an unrelated one is not.

## Phase 7: Scenario minimization

Requirements: FR-09.

- Delta-debugging style reduction over scenario elements and duration, with a run budget.

Exit criteria: the minimized scenario reproduces the failure and is no larger than the original.

## Phase 8: Regression test generation

Requirements: FR-10.

- Emit a pytest test and scenario file from a minimized scenario.

Exit criteria: a generated test runs under `uv run pytest` and detects the failure.

## Phase 9: Agentic orchestration

Requirements: FR-11, FR-13. New dependencies: `langgraph`.

- LangGraph workflow over typed tools for the steps of phases 3 to 8.
- Deterministic policy so the workflow runs without an LLM.
- Diagnosis report.

Exit criteria: the end-to-end workflow passes in CI without an API key.

## Phase 10: Dashboard

Requirements: FR-12. New dependencies: `streamlit`, `plotly`.

- Run browser, telemetry plots, diagnosis report view.

Exit criteria: the dashboard starts and displays a stored run and its findings.

## Phase 11: Evaluation and release

Requirements: NFR-05, NFR-08, NFR-10.

- Reproducible benchmark campaign; results published with seeds and configuration hashes.
- Documentation pass, license, tagged release.

Exit criteria: a reader can reproduce every published number from the README.

## Phase 12: Optional PyTorch research extension

- Sequence models over telemetry as an alternative diagnosis backend, compared against
  the scikit-learn baseline under the same evaluation protocol.
