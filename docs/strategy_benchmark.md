# Can machine learning choose the next counterfactual test?

An investigation of a failed run tests one hypothesis per simulation. This benchmark asks
whether machine learning finds a supported explanation with fewer simulations than
engineering rules. All numbers are from
[benchmarks/strategy_results.md](../benchmarks/strategy_results.md); the protocol is
ADR-047 in [decisions.md](decisions.md).

**Short answer:** yes on familiar scenario types, no on new ones. The learned strategy saves
0.30 to 0.40 simulations per failure, and that repays its training only after thousands of
investigations.

Setup: 465 training failures, 435 test failures from 960 fresh runs. The cost is the number
of tests up to the first supported finding. Knowing the answer in advance would cost 1.74.

| Question | Answer | Evidence |
|---|---|---|
| Does ML select useful tests earlier? | Yes | 1.83 tests per failure, against 2.13 for the best rule and 3.03 for random order. The first test already explains 80% of failures, against 64%. |
| Does it work on unseen scenarios? | New scenarios of a known type: yes. A new scenario type: no. | Trained without the tested type, it needs more tests than the rule without training for all three types (+0.09 to +0.54). |
| Is it better than engineering rules? | Yes on known types, and only for one kind of failure | 0.30 fewer tests than the best rule (95% interval 0.21 to 0.40) and 0.40 fewer than the best rule without training. Where a component repair explains the failure, it does not differ clearly from that rule (1.48 against 1.51). |
| How much training does it need? | 3,651 simulations; repaid after about 9,100 failures | A quarter of the data gives most of the gain (1.88 tests) for 911 simulations, repaid after about 2,600 failures. |
| What if several faults interact? | The advantage remains, but not because it understands interaction | 2.28 tests against 2.66. If only a joint repair helps (13 failures), it needs 5.23, the same as the rule without training. |

## What the result means

- **The gain is one skill.** The learned strategy recognises failures that happen although
  every component works, and tests that first. It is no better at telling the components
  apart than thresholds on telemetry.
- **The engine's default order is the weakest rule.** It tests the scenario last and needs
  3.32 tests, more than random order. Letting the scenario compete by the same thresholds
  gives 2.23 without any training. That change would be the cheapest improvement; it has
  not been made.
- **The classifier trained on fault labels is not useful here** (2.32). It predicts which
  component carried a fault, which is not the question of what explains the failure.
- **Quality is equal by construction.** A finding follows from the simulated runs, so all
  strategies reach the same findings with enough budget. With one or two tests the learned
  strategy explains more failures than any rule.

## Limits

- There are only four single tests, one simulator and synthetic faults. With more
  components the gap could be larger or smaller.
- The scenario type nearly decides the answer for cut-in and stop-and-go. Much of what can
  be learned here is that link, which is also why it does not transfer to a new type.
- One fixed order per type was added as a rule after the development results and before
  the test. After the test, only the presentation changed: the training effort is compared
  with a rule that needs no training, and the subset tables show that rule too.
- The test set has now been used. A changed strategy needs a recipe with a new seed.

## Reproduce

```bash
uv run autotrace-ai train-diagnosis --dataset large_v1
uv run autotrace-ai strategy-benchmark --dataset large_v1 --workers 3
```

This needs the `large_v1` store and simulates about 6,200 runs. The evidence is cached in
`data/strategy_benchmark`.
