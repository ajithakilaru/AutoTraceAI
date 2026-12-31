# Regression tests and continuous integration

A failure that was found, minimized and fixed should not come back unnoticed. `autotrace-ai
regression` turns a minimized failure into a version-controlled test definition and runs it
against two versions of the driving software.

**Scope.** The suite covers a few scripted scenarios in a simplified simulator with a
simulation-only controller. Passing it is not a safety validation, automotive or other.

## Two kinds of "failed"

| | Simulated safety failure | Failed software test |
|---|---|---|
| What happens | the simulated ego violates a safety requirement | code does not do what a test demands |
| Where it shows | verdict `FAIL` in a run, a comparison outcome | red pytest test |
| Is it bad? | expected for a defective version | always |

A regression test can therefore pass *because* a simulation fails: the defective version must
still show the recorded failure. Otherwise the case detects nothing, and the comparison is
invalid.

## Versions of the driving software

`configs/systems` holds versions of the observation processing and controller. The code is in
`src/autotrace_ai/systems`.

| Version | Difference | Stands for |
|---|---|---|
| `acc_v1_0` | the original pipeline, reference for nominal scenarios | - |
| `acc_v1_1_centre_gap` | gap measured between vehicle centres, 5 m too large for two cars | distance observation bias |
| `acc_v1_1_smoothed_speed` | relative speed averaged over 4 s, so it lags | relative velocity observation delay |
| `acc_v1_1_brake_queue` | brake commands wait 1.5 s in a queue | braking response delay |
| `acc_v1_2` | corrected: bumper-to-bumper gap, no smoothing, no queue | - |

The defects of the 1.1 versions are intentional and synthetic. They are mistakes in ordinary
code and its configuration, not injected faults: the fault injector is off in every regression
run. The correction changes that code path. It does not touch the scenario, the controller
tuning or the requirements. Version 1.2 gives bit-identical telemetry to 1.0 in the scenarios
that a test compares.

## Case definitions

`regression/cases/failures` and `regression/cases/nominal` hold one JSON file per case,
complete in itself:

- the scenario with its controller tuning, its hash and the seed;
- the recorded version, and for a failure case the expected failure signature;
- the relevant requirements: the violated ones, or all for a nominal case;
- the simulator and its version, and the package version;
- where it comes from: run, minimization and original scenario.

A definition whose scenario, seed or requirements were edited no longer matches its hash and is
rejected on loading. Relaxing a requirement to make a version pass is therefore not possible
without exporting the case again, which shows in review.

## Comparison

Both versions run the same scenario object and seed. **All** requirements of the scenario are
judged for both, not only the relevant ones.

| Outcome | Rule | Satisfies the suite |
|---|---|---|
| `fixed_failure` | baseline fails, candidate passes everything | yes |
| `unchanged_pass` | both pass | yes |
| `persistent_failure` | both fail, and the candidate violates nothing new | no |
| `new_regression` | the candidate violates a requirement that the baseline satisfies | no |
| `invalid_comparison` | a run could not be judged, another simulator version is installed, or the recorded version did not repeat the recorded behaviour | no |

"The recorded behaviour" is compared with the same strict predicate as in
[minimization](minimization.md#the-same-failure). Any collision is not enough.

## Results

On 2026-12-30, `autotrace-ai regression run` with HighwayEnv 1.12.2 gave:

| Case | Defective or reference version | `acc_v1_2` | Outcome |
|---|---|---|---|
| `centre_gap` | collision, SR-001 and SR-003, from 9.90 s | pass | fixed failure |
| `smoothed_speed` | time-to-collision violation, SR-002, from 8.50 s | pass | fixed failure |
| `brake_queue` | collision, SR-001, SR-002 and SR-003, from 8.00 s | pass | fixed failure |
| six nominal scenarios | pass | pass | unchanged pass |

The two example scenarios that fail without any defect, `cut_in_close` and
`cut_in_dense_traffic`, are not nominal cases. Version 1.2 fails them too: it corrects the
three defects and is not a better controller.

## Usage

```bash
# Corrected version against every case (the defaults)
uv run autotrace-ai regression run

# Any two versions
uv run autotrace-ai regression run --baseline configs/systems/acc_v1_0.json \
    --candidate configs/systems/acc_v1_1_centre_gap.json

# New case: minimize a failure of a version, then export it
uv run autotrace-ai minimize configs/scenarios/stop_and_go_traffic.json \
    --system configs/systems/acc_v1_1_centre_gap.json
uv run autotrace-ai regression export --name my_case \
    --minimization data/minimizations/<minimization id> --output regression/cases/failures

# New nominal case
uv run autotrace-ai regression export --name my_nominal_case \
    --nominal configs/scenarios/cut_in.json --system configs/systems/acc_v1_0.json \
    --output regression/cases/nominal
```

The export runs the scenario once more and writes nothing unless the version behaves as
claimed. `tests/regression/test_regression_cases.py` picks up every definition, so a new case needs no
code. A failure that came from an injected fault can be exported only with a `--system` that
shows the same failure.

| Exit code | Meaning |
|---:|---|
| 0 | the candidate satisfies every case |
| 1 | at least one comparison is invalid |
| 2 | unusable input |
| 3 | the suite ran, and a failure persists or is new |

Each run is stored in `data/regression/<id>`: `public/regression.json` with every comparison,
`public/report.md`, and the runs with telemetry in the layout of an experiment store. The
classification is applied again whenever the JSON is loaded.

## GitHub Actions

Two workflows run on every pull request, on every push to `main`, and by hand (Actions tab,
choose the workflow, *Run workflow*).

| Workflow | Job | Does | Artifact |
|---|---|---|---|
| `ci.yml` | lint and types | `uv sync --locked`, Ruff, mypy | - |
| | tests (Linux, Windows) | Pytest with coverage | `tests-<os>`: JUnit XML, coverage XML and HTML |
| `simulation.yml` | deterministic simulations (Linux, Windows) | repeats headless runs and compares digests, also with the committed ones; renders a GIF | `simulations-<os>` |
| | regression tests (Linux, Windows) | `regression run`; checks that a defective version gives exit code 3 | `regression-<os>`: reports and runs |

Artifacts are kept for 14 days; download them at the bottom of a workflow run's page. The
regression report is also shown on that page.

A red *CI* workflow means broken software. A red *regression tests* job means that the
corrected version no longer satisfies the suite, or that a defective one no longer fails as
recorded; the exit code and the report say which.

The workflows use no secret, API key, GPU or paid service: only the free standard runners. A
test checks the workflow files for this.

### The same locally

```bash
uv sync --locked --extra cpu
uv run ruff check .
uv run ruff format --check .
uv run mypy
uv run pytest --cov
uv run pytest tests/regression/test_golden_runs.py
uv run autotrace-ai regression run
```
