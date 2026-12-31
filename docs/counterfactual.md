# Counterfactual investigation

`autotrace-ai investigate` tests why a run failed. It repeats the failed run, makes one
component at a time behave nominally in the *unchanged* scenario, and looks at whether the
failure disappears. It does not know which fault was injected, or whether one was.

A **supported** factor is one whose repair removes this failure, in this simulator and this
scenario. It is not proof of a sole root cause. Results for every fault mechanism are in the
[demonstration](counterfactual_demo.md).

## Usage

```bash
# A scenario file, with a synthetic fault in the original run
uv run autotrace-ai investigate configs/scenarios/stop_and_go.json \
    --fault configs/faults/distance_observation_bias.json

# Two faults at once; also repair pairs; also try an easier environment
uv run autotrace-ai investigate configs/scenarios/emergency_braking.json \
    --fault configs/faults/braking_response_delay_severe.json \
    --fault configs/faults/relative_velocity_observation_delay_severe.json \
    --pairs --larger-gap 30 --budget 12

# A failed run of an experiment store
uv run autotrace-ai investigate --store data/store --run <run id>
```

| Option | Meaning |
|---|---|
| `--strategy rule_guided` / `random` | Order of the tests. `--strategy-seed` seeds the random one. [strategy_benchmark.md](strategy_benchmark.md) measures them against learned orders. |
| `--budget N` | Most simulations, the reproduction included (default 10). |
| `--pairs` | Repair pairs if no single repair removes the failure. |
| `--larger-gap M`, `--gentler-braking FACTOR` | Easier environments, as context. |
| `--stop-at-first-support` | Stop early; the other components stay untested. |
| `--rerun` | Simulate again although the same result is stored. |

## Who sees what

| | Engine (`counterfactual`) | Execution side (`faults.counterfactual`) |
|---|---|---|
| Scenario, telemetry, verdict, failure signature | yes | yes |
| Requested repair | chooses it | applies it |
| Injected faults, or whether there are any | no | yes |
| True distances, speeds and safety metrics | no | yes, for the operator afterwards |

The engine is typed against the protocol `CounterfactualSimulator`. `tests/integration/test_boundary.py`
checks that it imports no ground truth, and a test shows that two hidden setups with the
same public behaviour give the same result.

## Steps

1. **Reproduce.** The original runs again with nothing changed. If the telemetry is not
   bit-identical, the investigation stops: a later difference could not be attributed.
2. **State hypotheses** from public telemetry: one per component, and one that the scenario
   fails anyway. Every component is always a hypothesis; the indicators only order the tests.
3. **Repair single components.**
4. **Run with every component nominal**, which tests the scenario itself.
5. **Repair pairs**, if asked for, if no single repair removed the failure and if the failure
   does not remain with everything nominal.
6. **Change the environment**, if asked for.

It stops when everything is tested, the budget is used up, a repair removed the failure (on
request), two runs could not be judged, or the original was not reproduced. A request that
was simulated before is answered from memory. Hypotheses that were not reached are reported
as inconclusive and listed as untested.

### Telemetry indicators

| Component | Indicator | Suspicious from |
|---|---|---:|
| `brake_actuation` | RMS difference between commanded and measured braking | 0.5 m/s² |
| | time from brake command to deceleration | 0.3 s |
| `distance_sensing` | gap still observed at the moment of a collision | 1 m |
| | jump of the observed gap not explained by the relative speed | 20 m/s |
| `relative_speed_sensing` | lag of the observed relative speed behind the gap's rate | 0.3 s |
| | median mismatch of the two | 0.5 m/s |

These are research assumptions for this simulator, whose signals are ideal unless something
malfunctions.

## What stays the same

A component repair uses the very same scenario object: initial conditions, traffic script,
controller, requirements and seed. The engine compares scenario hash, seed, simulator
version and the initial ego state of every run, and stops if anything else differs.

What is held fixed is the *behaviour policy* of the traffic and the random seed, not recorded
trajectories. The simulator computes the closed loop anew, so vehicles can respond to what
the repair changes. Today the traffic is scripted and draws no random numbers, so it does
the same in every repair up to a collision.

## From runs to findings

Each run is compared with the original by public outcome:

| Effect | Condition |
|---|---|
| failure removed | the run passes every requirement |
| failure reduced | still fails, but fewer requirements, a milder failure mode, or at least 0.5 s later |
| failure changed | better in one respect, worse in another |
| failure remains | the telemetry changed, the failure did not improve |
| no change | bit-identical telemetry |
| unusable | the run failed to execute or could not be judged |

| Effect of the repair | Component or pair | Every component nominal (scenario difficulty) |
|---|---|---|
| removed | SUPPORTED | NOT_SUPPORTED |
| reduced, changed | INCONCLUSIVE | INCONCLUSIVE |
| remains | INCONCLUSIVE, or NOT_SUPPORTED if the scenario fails anyway | SUPPORTED |
| no change | NOT_SUPPORTED | SUPPORTED |
| unusable, not tested | INCONCLUSIVE | INCONCLUSIVE |

"Remains" is inconclusive because the repair did change the run: the component acted, and may
contribute together with another one.

The conclusion is *one supported factor*, *multiple supported factors* (each repair is enough;
ambiguous), *joint factors* (only a paired repair is enough), *scenario difficulty* or
*inconclusive*. The report lists what stays open.

### Repairs and easier environments

A larger gap or gentler braking of the traffic can remove a failure too. That shows how
demanding the scenario is, not that a component was at fault. Such runs have their own
purpose, `environment_change`, they change the scenario hash, and the status rule ignores
them.

## Output

Each investigation gets a folder `data/investigations/<id>`, laid out like an experiment
store. A store the original came from is opened read-only and never changed.

| File | Content |
|---|---|
| `public/investigation.json` | The complete record (`InvestigationResult`) |
| `public/report.md` | The public report |
| `public/catalog.duckdb`, `public/telemetry/` | Every run, the experiments that link parent and child, and one finding per hypothesis |
| `ground_truth/investigation.json` | Hidden setup and the oracle's evaluations |
| `ground_truth/safety_comparison.md` | True safety metrics of every run, for the operator |

Loading a record applies the rules above again. A status, conclusion, budget count or lineage
that does not follow from the runs is rejected. Limits are listed in
[limitations.md](limitations.md#counterfactual-investigation).
