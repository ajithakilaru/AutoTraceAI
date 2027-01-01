# Validation report

State of the project on 2026-12-31, package version 0.1.1. The results from GitHub were added on
2027-01-01, after the merge of pull request #9 (commit `eb7c61a`). It covers what was tested, what
was measured and what is still open. All of it is simulation. It is not a safety assessment of a
driving system.

Machine: Intel Core i5-6200U (2 cores, 4 threads), 7.9 GB memory, no GPU, Windows 10. The
container ran on the same machine in Docker Desktop 29.10.2.

## Readiness

| Area | Assessment | Reason |
|---|---|---|
| Simulation, telemetry and safety metrics | **Verified** | tests, golden runs, 72 of 72 repeated runs identical |
| Blind boundary and data partitions | **Verified** | import and storage tests; no scenario shared, no group split |
| Counterfactual investigation | **Verified** | tests; 48 of 48 engine runs agree with the benchmark |
| Scenario minimization | **Verified** | 36 of 36 failures preserved, checked independently |
| Regression suite | **Verified** | 9 of 9 cases with the corrected version; a defective one is rejected |
| Installation from scratch on Windows | **Verified** | empty folder and empty package cache |
| Clean installation on Linux without a container | **Verified** | on GitHub's Ubuntu machine; quick demo 8 of 8 |
| CPU container and dashboard service | **Verified** | built and run here and on GitHub; quick demo passed without network |
| Deployment workflow on GitHub | **Verified** | all three jobs passed on the pull request and on `main` |
| Operation without a key | **Verified** | both installations ran without one |
| Blind diagnosis | **Partially verified** | 86.0% on new failures, but weak for cut-ins and only for known fault types |
| Failure clustering | **Partially verified** | runs and repeats, but the clusters do not separate the faults |
| Agent with fixed rules | **Partially verified** | evidence is sound; loosely worded requests fail (1 of 15) |
| Requirements | **Partially verified** | one criterion not met, four partly met |
| Dashboard in a browser | **Partially verified** | checked by hand in Chrome on Windows in Phase 13; layout is not tested |
| Agent with a language model | **Not verified** | never evaluated; needs a paid service |
| Other simulators, real vehicles, automotive standards | **Not verified** | out of scope |

**Overall:** ready to be shown and used as a research and portfolio project on one machine. It
has a licence since 2027-01-01, but no release has been tagged. It must not be offered on a
network, because the dashboard has no login.

## Tests

Run on the final code with `uv run pytest --cov`, split into parts that ran at the same time:

| Part | Passed | Failed | Skipped |
|---|---:|---:|---:|
| Unit | 641 | 0 | 0 |
| Integration | 901 | 0 | 2 |
| Regression | 71 | 0 | 0 |
| **All** | **1,613** | **0** | **2** |

The two skipped tests call a paid language model. `ruff check`, `ruff format --check` and strict
`mypy` report no problem. No test was removed or weakened in this phase.

The [CI run on `main`](https://github.com/ajithakilaru/AutoTraceAI/actions/runs/53182506566) gave the same totals on Ubuntu and on Windows: 1,613
passed, none failed, 2 skipped, coverage 93%.

Coverage of lines and branches is 93% overall. By package:

| Critical part | Coverage | Other part | Coverage |
|---|---:|---|---:|
| `safety` | 98% | `ml` | 93% |
| `simulation` | 94% | `agents` | 96% |
| `control` | 98% | `regression` | 94% |
| `telemetry` | 94% | `storage` | 92% |
| `diagnosis` | 100% | `datasets` | 90% |
| `counterfactual` | 96% | `dashboard` | 92% |
| `minimization` | 97% | `benchmarks` | 81% |

`benchmarks` is lowest: the tests run its new evaluation code on small samples only, and some
sections ran only in the evaluation itself. The dashboard's page scripts run in tests, but the
coverage tool does not see them.

## Requirements

[traceability.md](traceability.md) maps every criterion to code and tests. Not fully met:

| Criterion | Status | Gap |
|---|---|---|
| FR-02 AC1 | Not met | There is no lateral controller. The ego only accelerates and brakes. |
| FR-10 AC1 | Partly met | A regression case is a definition run by one shared test, not a generated pytest file. |
| FR-11 AC1 | Partly met | The agent does not export regression cases. |
| FR-13 AC1 | Partly met | The diagnosis report does not name a regression test. |
| NFR-05 AC1 | Partly met | `agent_results.md` and `strategy_results.md` name no configuration hash. |

No unfinished stubs were found in `src`.

## Reproducibility

- Every example scenario ran with every example fault in two separate processes. All 72 pairs
  agree in telemetry, verdict and metrics. The only field left out is the time stamp.
- The committed golden runs match bit for bit on this machine and, in the
  [simulation workflow](https://github.com/ajithakilaru/AutoTraceAI/actions/runs/53182506572), on Linux and Windows.
- The investigation and minimization demonstrations are generated again by tests and compared.
- Not shown: other processor architectures and other dependency versions.

## Data leakage and method

| Risk | Finding |
|---|---|
| Related runs in training and test | Partitions are grouped by base scenario. 0 of 333 groups are split. |
| Test data seen before | The evaluation part of `large_v1` had been scored before. A new dataset, `release_test_v1`, was made; none of its scenarios occurs in another recipe. |
| Fitting on test data | Scaling, imputation, models and settings use development and validation runs only. |
| HDBSCAN | It cannot assign new points and is fitted on all failures without labels. Its test clusters are not predictions. |
| Labels in features | Features come from public signals; tests check that blind code cannot reach labels. |
| Knowledge of the author | **Remains.** The same person designed the faults and the features. |
| Same generator | **Remains.** Training and test share simulator, controller and parameter ranges. |
| Dependent samples | Intervals resample base scenarios, not single runs. |

Two parts of the evaluation code were corrected after a first run. Neither changed a method that
is evaluated:

- Minimization first drew several variants of the same scenario. It now takes one failure per
  base scenario. Both samples gave 36 of 36.
- The timing first used failures of mostly one short scenario. They are now spread over all.

## Benchmark results

Command: `uv run autotrace-ai release-benchmark`. All figures, seeds and hashes are in
[release_results.md](../benchmarks/release_results.md).

**Diagnosis**, 228 new failures, share with the right mechanism ranked first:

| Failures | Trained model (95% interval) | Comparison with passing runs |
|---|---|---|
| All (228) | 86.0% (80.7% to 91.2%) | 64.9% |
| Cut-in (133) | 77.4% (68.9% to 85.2%) | 56.4% |
| Emergency braking (74) | 97.3% (93.1% to 100%) | 71.6% |
| Stop-and-go (21) | 100% (few cases) | 95.2% |

In cut-ins, 15 of 28 distance faults were missed; 14 of them were taken for "no component".

**Clustering** of the same failures is weak. K-Means finds two groups that are unrelated to the
fault (adjusted Rand index -0.003; 0 is chance). HDBSCAN reaches 0.185 at best. The clusters are
no substitute for the diagnosis.

**Order of counterfactual tests**, 341 new failures, equal numbers of simulations:

| Order | Mean tests | Explained with 2 simulations | with 3 | with 5 |
|---|---|---|---|---|
| Learned from outcomes | 1.95 | 79.5% | 83.9% | 84.2% |
| Best rule (order per scenario type) | 2.29 | 63.9% | 73.9% | 84.2% |
| Random | 3.15 | 22.1% | 43.5% | 84.2% |
| **Default of the engine** (`rule_guided`) | 3.47 | 30.5% | 32.0% | 84.2% |

- The learned order needs 0.34 tests fewer than the best rule (95% interval 0.22 to 0.48).
- **The engine's default order needs more tests than a random order.** The earlier benchmark
  found the same. With 5 simulations the order no longer matters.
- 15.8% of the failures have no supported explanation within 5 simulations.

**Minimization**: all 36 failures, each from another base scenario, failed in the same way after
minimization in a new simulator. Complexity fell from 12.0 to 2.2 on average with 4.1
simulations. The added traffic was irrelevant by construction, so this is an easy case.

**Agent with fixed rules**: every finding cites valid evidence, no number was wrong and no budget
was exceeded. It chose the right tools for 39 of 39 plainly worded requests, which the rules had
been corrected for, and for 2 of 15 paraphrases (1 of 15 met every expectation).

## Runtime and memory

One process on the machine above, nothing else running:

| Measure | Result |
|---|---|
| One simulation with its verdict, s | 0.280 (0.078 to 1.234) |
| Simulated seconds per second | 61 (22 to 144) |
| One counterfactual investigation, s | 0.46 (0.41 to 4.10) |
| Simulations per investigation | 5 (5 to 8) |
| One minimization, s | 0.18 (0.16 to 3.45) |
| Feature extraction per run, ms | 29.8 |
| Diagnosis model per run, ms | 0.0033 |
| Training the diagnosis model, s | 5.0 |
| Peak memory after loading, MB | 271 |
| Peak memory after simulations, MB | 297 |
| Peak memory after learning, MB | 345 |

Starting any command takes about 11 s, even `--help`. The dashboard container used 330 MB when
idle.

## Installation and deployment

| Check | Result |
|---|---|
| Empty folder, empty package cache, runtime packages only (Windows) | installed in 3 min 10 s; quick demo 8 of 8 |
| Unit tests in that folder | 641 passed |
| Container build | succeeded; 1.62 GB, 363 MB compressed; no PyTorch |
| `docker compose run --rm demo`, networking off | 8 of 8 steps in 2 min |
| `docker compose up`, dashboard | healthy after about 1 min; page and health check answer on 127.0.0.1 |
| Restrictions | user 10001, read-only file system, no capabilities, only the data folder writable |
| Installing the wheel alone | not supported: it holds no configuration or sample data |
| [Deployment workflow on `main`](https://github.com/ajithakilaru/AutoTraceAI/actions/runs/53182506546), clean installation | Ubuntu and Windows: quick demo 8 of 8 |
| The same workflow, container | built; quick demo 8 of 8 with networking off; dashboard healthy, user 10001, on 127.0.0.1 only |

The clean installation was tried shortly before the last corrections to the evaluation code and
to the dashboard address option; the workflow repeated it with the final code. The container was
built from the final code. The workflow does not open the dashboard in a browser.

The demonstration dataset is [datasets/sample](../datasets/sample): 18 runs with their own seed.
None of its scenarios occurs in another dataset, and a test regenerates it and compares the digest.

## Security

| Subject | Finding |
|---|---|
| Secrets | None in the source or the Git history. The scanner's hits are hashes of golden runs and one test value. |
| Agent tools | Ten fixed, typed tools. No shell, code or database query. Budget and approval are enforced in the tools. |
| Input | JSON is validated by strict schemas. No `eval`, `pickle`, unsafe YAML or shell call. Two SQL statements are assembled from fixed column names and quoted paths, not from user input. |
| Outgoing requests | **Fixed:** when listening on all addresses, as in the container, Streamlit asked an outside service for the machine's public address. |
| Vulnerable packages | One: Pillow 13.0.0, CVE-2026-137940, in `ImageMath`, which the project does not use. No fixed version exists. |
| Access control | None. The dashboard listens on 127.0.0.1 only. |

## Licences

The runtime packages are permissive, except `pygame-ce` (LGPL) and `certifi` and `meteorjson`
(MPL 2.0 in part); see [third_party_licenses.md](third_party_licenses.md). The project itself
is under the [Apache License 2.0](../LICENSE), added on 2027-01-01.

## Unresolved

1. The default order of counterfactual tests should be replaced; `rule_suspicion` needs no
   training and took 2.36 tests. This changes stored results and was left for a separate decision.
2. Lateral control: implement it or change the requirement.
3. The agent needs a language model for loosely worded requests, and none has been evaluated.
4. Distance faults in cut-ins are often missed, partly because the sensor does not see the
   vehicle that collides.
5. Pillow should be updated when a fixed version appears.
6. Commands start slowly.

More limits are listed in [limitations.md](limitations.md).
