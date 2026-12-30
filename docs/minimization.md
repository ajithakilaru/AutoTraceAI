# Scenario minimization

`autotrace-ai minimize` shrinks the scenario of a failed run while the **same** failure is
preserved. A small scenario is easier to understand and quicker to repeat. Results for real
failures are in the [demonstration](minimization_demo.md).

## Usage

```bash
# A scenario file, with the synthetic fault of the original run
uv run autotrace-ai minimize configs/scenarios/stop_and_go_traffic.json \
    --fault configs/faults/distance_observation_bias.json --export data/small.json

# No fault: the scenario itself is too demanding. Also round numbers.
uv run autotrace-ai minimize configs/scenarios/cut_in_dense_traffic.json --numbers

# A failed run of an experiment store (opened read-only)
uv run autotrace-ai minimize --store data/store --run <run id>
```

| Option | Meaning |
|---|---|
| `--budget N` | Most simulations in total, the reproduction included (default 100). |
| `--timing-tolerance S` | Largest accepted shift of the failure (default 0.5 s). |
| `--numbers`, `--numbers-budget N` | Afterwards round numbers, with at most N simulations (default 40). |
| `--export PATH` | Also write the minimized scenario to this file. |
| `--rerun` | Simulate again although the same result is stored. |

Each result gets a folder in `data/minimizations`. Its public half holds
`minimized_scenario.json`, `minimization.json` with every attempt and run identifier,
`report.md`, and the telemetry of every run. The ground-truth half holds the hidden defect and
the true safety metrics.

## The same failure

A candidate that also ends in a collision is not good enough. It must match the original in
all of these:

| What | Rule |
|---|---|
| Failure mode | the same most severe violation |
| Violated requirements | exactly the same set, neither more nor fewer |
| Affected actor | the same vehicle |
| Triggering event | the last scripted event of that vehicle before the violation: same kind, and its time within the tolerance |
| Delay | from the trigger to the violation, within the tolerance |
| Event sequence | between the two: the same emergency braking, violations and collision, with the same vehicles, in the same order |

Candidates are always compared with the original, never with the previous candidate, so small
shifts cannot add up. The trigger separates two episodes with the same vehicle, such as the
first and the second stop in stop-and-go traffic. Controller state changes are left out: they
also react to traffic that has nothing to do with the failure.

## Complexity

The measure is the unweighted sum of three counts:

- **Optional actors:** traffic that is neither principal nor the affected actor.
- **Events:** all scripted events.
- **Configuration elements:** lanes beyond the first, optional settings of the traffic or road
  that differ from their default, and 1 if the scenario runs on for more than 1 s after the
  last violation of the original.

It counts elements. It says nothing about how hard a scenario is to drive.

## What may be removed

| Rule | Goes with it |
|---|---|
| Remove an optional actor | its events and settings |
| Remove an event | later events of the actor that become impossible, or no longer change anything |
| Remove a lane | every lane further left |
| Reset an optional setting to its default | - |
| Cut the time after the failure | - (every remaining event must still fit) |

**Protected:** principal actors (`background: false`), the affected actor even if it is
background traffic, and the triggering event. **Never touched:** the ego, the controller, the
safety requirements, the seed, the physics step, the control period, and the defect. The
engine does not know the defect; the execution side injects the same one into every candidate.

Before a candidate is executed, it must pass the schema, which includes the rule of its
scenario type, and the feasibility check, for example that traffic does not collide with
itself. Otherwise it is recorded as invalid and costs no simulation.

## Search

1. **Reproduce.** The original must repeat bit for bit, or nothing is simplified.
2. **Actors.** Delta Debugging (`ddmin`) first removes groups by lane, then single actors.
3. **Events.** The same, with groups by actor.
4. **Configuration.** The same, without groups.
5. **Repeat** 2 to 4 until a whole round changes nothing: removing an event can make an actor
   removable.
6. **Final check.** Every element that is left is removed on its own.
7. **Round numbers**, if asked for, then repeat 2 to 6.

Equal candidates, found by scenario hash, are simulated once.

Rounding is a separate, bounded search. It covers positions, speeds, times and rates of the
remaining traffic. For each number the coarsest rounding is tried first, within 5 m, 1 m/s,
0.5 s or 0.5 m/s². These bounds are project-specific research assumptions.

## What the status claims

| Status | Claim |
|---|---|
| `one_minimal` | 1-minimal under the rules above: every remaining unprotected element was removed on its own, and the scenario became invalid or the failure changed. |
| `locally_minimized` | The search finished, but some single removal could not be judged, for example because the simulation failed. |
| `incomplete_budget` | The budget ran out. The scenario still fails as required, but may shrink further. |
| `not_reproduced` | Nothing was simplified. |

No status claims a global minimum. Two elements that can only go together, across the groups
that were tried, would be missed, and so would any simplification without a rule.

`MinimizationResult` derives the status, the complexity and the chain of accepted attempts
again on every load, and rejects a record whose claim its attempts do not prove. 1-minimality
is about removals; it says nothing about rounded numbers.

## Limits

- An element can stay only because the scenario type demands it. In the first demonstration
  the lead's drive-off after the collision stays, because `stop_and_go` requires one, and it
  keeps the scenario slightly longer than the failure needs.
- The strict comparison rejects some candidates that a person might accept as the same failure.
- The preserved failure is that of the original run in this deterministic simulator, with its
  defect. The minimized scenario need not fail with another defect or controller.

## Sources

- A. Zeller and R. Hildebrandt, "Simplifying and Isolating Failure-Inducing Input", IEEE
  Transactions on Software Engineering 28(2), 2002 (`ddmin`, 1-minimality).
- G. Misherghi and Z. Su, "HDD: Hierarchical Delta Debugging", ICSE 2006 (coarse to fine).
