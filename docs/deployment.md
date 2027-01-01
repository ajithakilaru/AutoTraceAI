# Installation and deployment

AutoTrace AI runs on a CPU, offline and without any key. There are two supported ways. The
results of trying both are in [validation_report.md](validation_report.md).

## Local installation

Needs [uv](https://docs.astral.sh/uv/). uv installs Python 3.11 if it is missing.

```bash
uv sync --locked --no-dev
uv run --no-sync autotrace-ai quick-demo
uv run --no-sync autotrace-ai dashboard
```

Run the commands in the project folder: they read `configs/`, `datasets/sample/` and
`regression/`. The wheel holds the code only, not these files, so installing it alone is not
a supported way to use the project.

## Container

Needs Docker with Compose.

```bash
docker compose run --rm demo      # the complete workflow, with networking switched off
docker compose up --build         # dashboard on http://127.0.0.1:8501
docker compose down               # stop; add --volumes to delete the results as well
```

`AUTOTRACE_PORT=8600 docker compose up` uses another port. Results are kept in the volume
`autotrace-data`. Any other command works too:

```bash
docker compose run --rm dashboard regression run
```

What the configuration does:

- The process is not root, its file system is read-only except for the data volume and `/tmp`,
  and it has no Linux capabilities.
- The port is published on `127.0.0.1` only. **The dashboard has no login.** Anyone who can
  reach it can start simulations, so do not publish it without an access control in front.
- The image holds the 18 sample runs and the diagnosis model, no PyTorch and no key. The
  language model mode is not configured in it.

## Quick demo

`quick-demo` runs eight ordinary commands and checks each result: it judges a faulty run,
checks the sample store, ranks hypotheses, tests them by simulation, minimizes a failure,
exports it as a regression case, checks the corrected version against it and asks the agent.
It writes to `data/quick_demo` and replaces only a folder that it made itself. Exit code 0
means that every step gave the expected result.

Two things in it are not computed on the spot: the sample runs
([datasets/sample](../datasets/sample)) and the diagnosis model
([configs/models](../configs/models)), which was trained on `large_v1`. No scenario of the
sample occurs in the data that the model was trained on.

## Release evaluation

```bash
uv run autotrace-ai release-benchmark
```

This generates the missing datasets (about 2,500 runs), measures every part of the project and
writes [release_results.md](../benchmarks/release_results.md). Finished sections are kept in
`data/release` and used again; `--rerun` measures them anew and `--only agent` runs one
section. It reads fault labels, so its section files belong to the ground-truth side.
