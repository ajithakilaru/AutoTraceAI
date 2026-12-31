# Dashboard

A local Streamlit application over the engines of this project. It shows stored simulation
runs and starts new experiments. It contains no diagnosis, safety or simulation logic.

## Start

Run this from the project folder:

```bash
uv sync
uv run autotrace-ai dashboard
```

The dashboard opens at <http://127.0.0.1:8501>. Stop it with Ctrl+C.

| Option or variable | Effect |
|---|---|
| `--port 8600` | Use another port. |
| `--no-browser` | Do not open a browser. |
| `AUTOTRACE_DATA` | Folder for results and generated datasets. Default: `data`. |
| `AUTOTRACE_ROOT` | Project folder. Default: this checkout. |

No dataset is needed: without one, the dashboard shows the committed sample of 18 real runs
and labels it as sample data. The clustering page needs a larger dataset, see
[datasets.md](datasets.md).

The AI Investigator works with fixed rules. To use a language model, configure it as in
[agent.md](agent.md) and start with `uv run --env-file .env autotrace-ai dashboard`. Requests
and public metrics then go to that service, which may charge for them.

## Pages

| Page | What it does |
|---|---|
| Overview | Number of runs, verdicts, failure distribution, recent investigations, regression status |
| Scenario Manager | Create, edit, validate, import, export and save scenarios |
| Simulation Lab | Run a scenario with a software version; replay, telemetry and safety metrics |
| Failure Explorer | Search failed runs; telemetry, failure events, controller states |
| ML Clustering | Embedding, cluster profiles, representative runs, comparison of approaches |
| Counterfactual Lab | Test repairs of a failed run, ranked automatically or chosen; evidence and comparison |
| AI Investigator | Ask the [agent](agent.md); tool progress, findings with evidence, approvals |
| Scenario Minimizer | Shrink a failing scenario; every attempt; download the result |
| Regression Testing | Compare two software versions on the regression cases |
| Benchmarks and Reports | Committed benchmark results; JSON and Markdown export |
| Ground-truth Evaluation | Compares finished investigations with the injected faults |

## Demonstration

All steps use the sample data and ran on 2026-12-31 in Chrome with version 0.1.1:

1. **Simulation Lab**: run `cut_in_close` with `acc_v1_0`. The run fails with a collision at
   6.05 s, without any fault. The replay ends with the contact.
2. **Counterfactual Lab**: select run `r08446d99f3c43f7dd5cd` and start the automatic tests. In
   5 simulations, distance sensing becomes a supported contributing factor, because the run
   passes with it repaired. The other repairs are not supported.
3. **Scenario Minimizer**: approve 12 simulations for the same run. Its complexity goes from 5
   to 2, and the failure is preserved.
4. **AI Investigator**: ask "Investigate run r08446d99f3c43f7dd5cd and minimize its scenario."
   The agent stops for approval before the minimization, then reports the same factor with
   references.
5. **Regression Testing**: approve 18 simulations. `acc_v1_2` satisfies 9 of 9 cases: 3 fixed
   failures and 6 unchanged passes.
6. **Ground-truth Evaluation**: turn on the ground truth to compare an investigation with the
   fault that was injected.

`tests/integration/test_dashboard.py` repeats steps 1 to 4 and 6 through the pages with real
simulations, and step 5 below the page.

![Simulation Lab at the moment of the collision](images/dashboard/simulation_lab.png)

![Counterfactual Lab with one supported contributing factor](images/dashboard/counterfactual_lab.png)

## Rules

**Hidden data.** The pages are blind code: they cannot import ground truth, and a test checks
their text for the injected fault after an investigation. For stored runs they show observed
gaps and TTC, which a faulty sensor distorts. Runs of the Simulation Lab are the exception:
the user chose the whole setup and no fault is injected, so true metrics and positions are
shown. The Ground-truth Evaluation page is separate code in `benchmarks` and shows nothing
until its switch is turned on.

**Experiments.** Pages reach the engines only through the `Workbench` protocol, implemented in
`faults/dashboard.py`.

- One worker runs one experiment at a time. At most 5 can be active or waiting.
- An identical request that is still active is not started again, and a finished one is read
  from disk, because equal input gives an equal result.
- More than 5 simulations need approval. More than 100 are refused; use the command line.
- The original stores are only read. New results go below `data/`.

**Fresh results.** Cached tables are keyed by the size and modification time of the files
behind them, so a new run or result appears on the next page update. A result file that no
longer satisfies its schema is not shown.

**Errors.** Expected problems are explained on the page. For unexpected ones only the type is
shown, because a message could contain hidden values; details are in the server log.

## Limits

- Made for one user on one machine. There is no login, so it listens on 127.0.0.1 only.
- An experiment that has started cannot be cancelled. Restarting the server loses the list of
  active experiments and the conversation, but no finished result.
- The road is stretched across its width, so vehicles look wider than they are.
- Leaving a page during a replay can log a Plotly error in the browser console. It was seen
  once and had no visible effect.
