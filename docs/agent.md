# Investigation agent

`autotrace-ai agent ask` answers a request about recorded runs. It reads recorded data, states
hypotheses, tests them by counterfactual simulation and writes a report in which every
statement cites a run and a metric. It is a LangGraph workflow around the engines that already
exist; it computes nothing about safety itself.

```bash
# Fixed rules, no language model, no key
uv run autotrace-ai agent ask "Investigate run r08446d99f3c43f7dd5cd" --store datasets/sample

# A language model through OpenRouter; copy .env.example to .env first
uv run --env-file .env autotrace-ai agent ask "Why did r08446d99f3c43f7dd5cd fail?" \
    --store datasets/sample --mode llm
```

A real example: [demonstration](agent_demo.md).

## Who does what

| Part | Decides |
|---|---|
| Safety oracle, counterfactual engine, minimizer | what is true: verdicts, effects, statuses |
| Toolbox (`agents/tools.py`) | which calls are valid, affordable and approved |
| Graph (`agents/graph.py`) | what may happen next, when to stop, which findings are accepted |
| Policy: fixed rules or a language model | how to read the request, which allowed tool or test comes next, how to word a finding |

The language model fills in four small forms. It has no tools of its own. A wrong answer can
waste simulations within the budget or word something badly, but it cannot change a status.

## Workflow

```mermaid
flowchart TD
    I[interpret request] -->|refused| R[report]
    I --> E[retrieve evidence]
    E -->|question answered, or no failure| R
    E -->|minimize only| S
    E --> H[state hypotheses]
    H -->|no simulation asked for| R
    H --> S[select experiment]
    S -->|nothing left, or iteration limit| R
    S -->|expensive| A[ask a person]
    A -->|denied| S
    A -->|approved| X[execute]
    S --> X
    X --> V[evaluate evidence]
    V -->|open questions and budget left| S
    V -->|budget used up, or not reproduced| R
```

The state (`AgentState`) holds the request and its interpretation, the selected run, all tool
results (evidence and completed experiments), the hypotheses with their status, the remaining
budget, approvals, notices, the investigation status and the findings.

If a request names no run, the most severe and earliest matching failure is taken.

## Tools

| Tool | Uses | Returns |
|---|---|---|
| `list_failed_runs` | public store | failed runs, optionally by scenario type and failure mode |
| `get_run_details` | public store | scenario type, seed, traffic, versions, verdict |
| `get_telemetry_summary` | public telemetry | speeds, signal indicators with thresholds |
| `get_safety_metrics` | oracle verdict and failure signature | violated requirements, limits, times, *observed* distances |
| `get_failure_cluster` | stored clustering | cluster, size, representative run |
| `rank_hypotheses` | counterfactual engine, stored diagnoses | hypotheses, suspicions, model scores |
| `run_counterfactual` | counterfactual engine | effect of restoring components, new statuses |
| `minimize_scenario` | minimizer | status and complexity before and after |
| `get_regression_results` | latest stored suite | outcome per case |
| `generate_investigation_report` | the finished record | the report; called by the workflow only |

Arguments are typed: a run identifier, names from fixed lists, and bounded numbers. No tool
takes code, a command, a path or a query. True distances are hidden from the agent as from
every blind component, so its smallest gap is the one the sensor reported.

## Evidence and findings

| Kind | Meaning | Needs |
|---|---|---|
| observation | a recorded fact, no cause | a cited value |
| candidate hypothesis | not tested | the engine status `hypothesis` |
| supported contributing factor | its repair removed the failure | that engine status, and the counterfactual run cited |
| not supported | tested, the runs speak against it | the same |
| inconclusive | tested, not settled | the same |

For the hypothesis that the scenario itself is too difficult, "supported" means that the failure
stays with every component nominal.

Before a finding is accepted, code checks that

- every cited run and metric was returned by a tool;
- every number equals a cited value, rounded to the digits given and with the right unit;
- every run and requirement it mentions is in the cited evidence;
- the claimed status is the engine's, and exactly the hypothesis' components are named;
- an observation states no cause, and nothing claims a root cause or that something is safe.

A policy gets one chance to correct its draft. What still fails is dropped, kept in the record
under `rejected_findings`, and mentioned in the report. Hypotheses that a draft leaves out are
added with their status. The stored record repeats the check on loading.

## Limits and approval

| Limit | Default | Set by |
|---|---:|---|
| Simulations | 20 | `--budget`, `MAX_INVESTIGATION_RUNS` |
| Passes of the experiment loop | 10 | `MAX_AGENT_ITERATIONS` |
| One call without approval | 5 simulations | `AgentConfig.approval_per_call` |
| Total without approval | 10 simulations | `AgentConfig.approval_total` |
| Language model cost | USD 0.10 | `MAX_INVESTIGATION_COST_USD` |

The budget is counted at the simulator, so an experiment that crashes counts too. Approval is a
LangGraph interrupt; the command asks on the terminal. `--approve always` or `never` answers in
advance, and without a terminal the answer is no.

## When something goes wrong

| Problem | Reaction |
|---|---|
| Invalid tool arguments | nothing runs; the reason is recorded |
| A tool fails | recorded with the kind of error only, because its text could hold hidden settings |
| Data is missing | `unavailable`; nothing is made up instead |
| The failure does not repeat | nothing is tested; `insufficient_evidence` |
| The model answers with an invalid form | asked again with the reason, `MAX_LLM_RETRIES` times |
| The provider fails, or the cost limit is reached | the fixed rules finish the work; with `ENABLE_DETERMINISTIC_MODE=false` it stops and reports what was found |

## Privacy

With `--mode llm` the request, run identifiers and public metrics are sent to the configured
provider. Hidden labels cannot be sent, because the agent never has them. The API key is read
from the environment and is not logged or stored. LangChain can send traces to LangSmith if its
own `LANGSMITH_*` variables are set; this project sets none.

## Evaluation

`configs/agent/evaluation_v1.json` has 39 questions with the expected tools, cited metrics,
refusals, status and budget. `evaluation_paraphrases_v1.json` has 15 loosely worded ones.
Results and how to read them: [agent_results.md](../benchmarks/agent_results.md).

```bash
uv run autotrace-ai regression run      # two questions are about its results
uv run autotrace-ai agent evaluate
```

## Tests

- `tests/integration/test_agent.py` uses mocked models, good and misbehaving, and runs the
  provider code against a web server on the same machine. It needs no key.
- `tests/integration/test_agent_live.py` calls the configured provider and costs money. It runs
  only with `AUTOTRACE_LIVE_LLM_TESTS=1`; a key alone does not switch it on.

## Known limitations

- The fixed rules read keywords. They need plain requests and met 1 of the 15 paraphrases.
- No language model has been evaluated yet, so nothing is known about how well one does.
- The claim check covers references, numbers, statuses and some words. It does not understand
  sentences: "the run passes", citing a verdict of fail, would be accepted. Numbers in words
  ("two") are not checked. It also rejects some correct sentences, such as "not safe to use".
- Refusals are recognised by keywords and by the model. An unrecognised one is not dangerous,
  because no tool reaches the data, but the answer is then beside the point.
- The agent handles one run per request. It does not compare runs.
- It does not write regression cases. A person exports them with `autotrace-ai regression export`.
- Findings hold for one scenario in a simplified simulator. They are not a safety assessment.
