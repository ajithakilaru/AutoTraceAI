# Strategy benchmark: which counterfactual test first?

Does machine learning find a supported explanation of a failure with fewer simulations than engineering rules? Generated file; every number comes from simulations of this repository.

- Command: `uv run autotrace-ai train-diagnosis --dataset large_v1`
- Command: `uv run autotrace-ai strategy-benchmark --dataset large_v1`
- Training failures: 465 development failures, source `large_v1:bc0d87e51686a27a257d0373753d1e92adbc188efea168da5528e05e8c7751f0`
- Test failures: 435 of 960 fresh runs, source `strategy_test_v1:d60ef600acb03a731d171e25ddd92d5c57377e0766cf3ac362467ba42f9a09a1`
- Package version 0.1.1, feature specification `7502699cac1dc76c520b58eef5131c0cbe9bce3c1cfa2c9f9ce9c7116ee35136`
- Intervals: 95%, 2000 bootstrap samples of base scenarios, seed 0; differences are paired

## Method

Each failure was investigated once with every test: three component repairs, a run with every component nominal and, if none of these explained it, three paired repairs. A strategy only sets the order, so all are compared on the same deterministic runs. *Mean tests* counts simulations up to the first supported finding, or all 7 if there is none. The reproduction run, one per failure for every strategy, is not counted.

| Strategy | Order of the tests | Learned from |
|---|---|---|
| `random` | exact average over all orders | nothing |
| `rule_guided` | the engine's default: components by telemetry thresholds, the scenario last | nothing |
| `rule_suspicion` | the same thresholds, but the scenario competes with one minus the highest suspicion | nothing |
| `fixed_order` | always the same, most often useful first | training outcomes |
| `order_per_type` | a fixed order for each scenario type | training outcomes |
| `ml_diagnosis` | the diagnosis classifier's ranking | fault labels of development failures |
| `ml_outcome` | logistic regression per test on telemetry features | training outcomes, no fault labels |
| `best_possible` | knows the answer; a bound, not a strategy | - |

The penalty of the learned strategy and the reference rule were chosen on development failures only. The reference is the best rule there: **`order_per_type`**.

## Development failures

`ml_outcome` is judged by grouped cross-validation. Penalties: C=0.01 1.624, C=0.1 1.587, C=1 1.581 (selected), C=10 1.594 mean tests.

| Strategy | Mean tests | 95% interval | Explained by test 1 | by test 2 | by test 3 | Every supported finding by test 2 |
|---|---:|---:|---:|---:|---:|---:|
| `random` | 2.89 | 2.76 to 3.03 | 22.8% | 45.7% | 68.5% | 45.7% |
| `rule_guided` | 3.36 | 3.09 to 3.59 | 29.2% | 29.2% | 31.6% | 29.2% |
| `rule_suspicion` | 1.95 | 1.77 to 2.13 | 67.7% | 80.4% | 82.4% | 80.4% |
| `fixed_order` | 2.06 | 1.86 to 2.28 | 59.8% | 74.8% | 85.2% | 74.8% |
| `order_per_type` | 1.89 | 1.69 to 2.10 | 70.1% | 80.4% | 86.7% | 80.4% |
| `ml_outcome` | 1.58 | 1.40 to 1.78 | 86.0% | 90.8% | 91.0% | 90.8% |
| `best_possible` | 1.52 | 1.34 to 1.70 | 91.4% | 91.4% | 91.4% | 91.4% |

## 1. Does ML select useful tests earlier?

Fresh test failures.

| Strategy | Mean tests | 95% interval | Explained by test 1 | by test 2 | by test 3 | Every supported finding by test 2 |
|---|---:|---:|---:|---:|---:|---:|
| `random` | 3.03 | 2.86 to 3.20 | 22.9% | 45.0% | 66.3% | 41.6% |
| `rule_guided` | 3.32 | 3.05 to 3.57 | 32.2% | 34.5% | 36.1% | 33.8% |
| `rule_suspicion` | 2.23 | 1.99 to 2.45 | 62.5% | 73.6% | 75.6% | 72.9% |
| `fixed_order` | 2.35 | 2.12 to 2.59 | 50.6% | 69.0% | 81.1% | 67.1% |
| `order_per_type` | 2.13 | 1.90 to 2.37 | 64.1% | 76.6% | 82.5% | 72.2% |
| `ml_diagnosis` | 2.32 | 2.09 to 2.54 | 57.7% | 69.4% | 75.2% | 69.2% |
| `ml_outcome` | 1.83 | 1.61 to 2.05 | 80.2% | 85.1% | 86.7% | 84.6% |
| `best_possible` | 1.74 | 1.53 to 1.97 | 86.7% | 86.7% | 86.7% | 86.7% |

22 of 435 test failures have more than one supported finding; stopping at the first leaves the others untested. 45 have none, so every strategy runs all tests on them.

Quality: a finding follows from the runs, not from the strategy, so with enough budget all strategies end with the same findings. They differ only under a short budget, which the last four columns show.

## 2. Does it work on unseen scenarios?

No test scenario occurs in the training data, but the table above uses the same three scenario types. Here each type is left out of the training and then tested:

| Unseen type | Failures | `ml_outcome` trained without it | `ml_outcome` trained with it | `fixed_order` without it | `rule_guided` | `rule_suspicion` | Without it minus `rule_suspicion` |
|---|---:|---:|---:|---:|---:|---:|---:|
| cut_in | 224 | 2.86 | 1.75 | 2.63 | 4.29 | 2.46 | +0.41 (+0.02 to +0.80) |
| emergency_braking | 142 | 2.99 | 2.32 | 3.35 | 2.90 | 2.45 | +0.54 (+0.31 to +0.79) |
| stop_and_go | 69 | 1.13 | 1.07 | 3.62 | 1.04 | 1.04 | +0.09 (+0.01 to +0.17) |

## 3. Is it better than engineering rules?

Difference in tests per failure on the test failures; negative means fewer tests.

| Compared with | `ml_outcome` | Reading | `ml_diagnosis` | Reading |
|---|---:|---|---:|---|
| `rule_guided` | -1.49 (-1.70 to -1.27) | fewer tests | -1.00 (-1.16 to -0.83) | fewer tests |
| `rule_suspicion` | -0.40 (-0.53 to -0.28) | fewer tests | +0.09 (+0.02 to +0.15) | more tests |
| `fixed_order` | -0.52 (-0.66 to -0.40) | fewer tests | -0.03 (-0.25 to +0.18) | no clear difference |
| `order_per_type` (reference) | -0.30 (-0.40 to -0.21) | fewer tests | +0.19 (+0.00 to +0.37) | more tests |

## 4. How much offline training effort?

The training set took 3,651 simulations: 1,206 to find 465 failures and 2,445 to investigate them. `ml_diagnosis` needs only the first part, and the fault labels.

The rules `fixed_order` and `order_per_type` count the same training outcomes, so the effort is compared with `rule_suspicion`, which needs no training. The effort is repaid once the tests saved add up to the offline simulations.

| Strategy | Offline simulations | Tests saved per failure against `rule_suspicion` | Failures until the effort is repaid |
|---|---:|---:|---:|
| `ml_outcome` | 3,651 | 0.40 | 9,075 |
| `ml_diagnosis` | 1,206 | -0.09 | not shown to be repaid |

`ml_outcome` trained on part of the development base scenarios (10 random draws, seed 0). The last column uses the mean of the draws and has no interval:

| Share | Training failures | Offline simulations | Mean tests | Lowest to highest draw | Failures until repaid |
|---:|---:|---:|---:|---:|---:|
| 5% | 24 | 187 | 2.31 | 1.87 to 3.36 | never |
| 10% | 40 | 325 | 2.01 | 1.86 to 2.17 | 1,486 |
| 25% | 116 | 911 | 1.88 | 1.84 to 2.09 | 2,620 |
| 50% | 235 | 1,838 | 1.83 | 1.81 to 1.85 | 4,557 |
| 100% | 465 | 3,651 | 1.83 | 1.83 to 1.83 | 9,075 |

## 5. What happens when several faults interact?

Mean tests per subset. Training runs carried at most one fault.

| Subset | Failures | `random` | `rule_guided` | `rule_suspicion` | `fixed_order` | `order_per_type` | `ml_diagnosis` | `ml_outcome` | `best_possible` | `ml_outcome` minus `order_per_type` | `ml_outcome` minus `rule_suspicion` |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| all failures | 435 | 3.03 | 3.32 | 2.23 | 2.35 | 2.13 | 2.32 | 1.83 | 1.74 | -0.30 (-0.40 to -0.21) | -0.40 (-0.53 to -0.28) |
| no fault | 74 | 2.50 | 4.00 | 1.04 | 1.00 | 1.00 | 1.09 | 1.00 | 1.00 | +0.00 (+0.00 to +0.00) | -0.04 (-0.12 to +0.00) |
| one fault | 212 | 3.03 | 3.25 | 2.32 | 2.36 | 2.15 | 2.42 | 1.80 | 1.71 | -0.35 (-0.49 to -0.22) | -0.52 (-0.67 to -0.38) |
| two faults at once | 149 | 3.29 | 3.07 | 2.70 | 3.00 | 2.66 | 2.77 | 2.28 | 2.15 | -0.38 (-0.49 to -0.26) | -0.42 (-0.60 to -0.25) |
| a component repair explains it | 170 | 2.66 | 1.46 | 1.51 | 2.86 | 2.30 | 1.45 | 1.48 | 1.31 | -0.82 (-0.98 to -0.64) | -0.02 (-0.17 to +0.10) |

Failures with two faults, by how the repairs interacted:

| Subset | Failures | `random` | `rule_guided` | `rule_suspicion` | `fixed_order` | `order_per_type` | `ml_diagnosis` | `ml_outcome` | `best_possible` | `ml_outcome` minus `order_per_type` | `ml_outcome` minus `rule_suspicion` |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| either repair is enough | 22 | 1.67 | 1.00 | 1.00 | 2.64 | 1.86 | 1.00 | 1.00 | 1.00 | -0.86 (-1.09 to -0.64) | +0.00 (+0.00 to +0.00) |
| exactly one repair is enough | 54 | 2.50 | 1.26 | 1.30 | 2.54 | 1.87 | 1.43 | 1.30 | 1.00 | -0.57 (-0.85 to -0.31) | +0.00 (-0.24 to +0.22) |
| fails with every component nominal | 40 | 2.50 | 4.00 | 2.55 | 1.00 | 1.00 | 2.73 | 1.00 | 1.00 | +0.00 (+0.00 to +0.00) | -1.55 (-1.93 to -1.15) |
| no supported finding | 20 | 7.00 | 7.00 | 7.00 | 7.00 | 7.00 | 7.00 | 7.00 | 7.00 | +0.00 (+0.00 to +0.00) | +0.00 (+0.00 to +0.00) |
| only a joint repair is enough | 13 | 6.00 | 5.23 | 5.23 | 5.54 | 5.69 | 5.00 | 5.23 | 5.00 | -0.46 (-0.85 to -0.15) | +0.00 (-0.46 to +0.38) |

## Limits

- Training and test use the same simulator, controller, fault generators and clean signals. The features and thresholds were designed by someone who knew the fault families.
- Only four single tests exist, so no order can save more than three tests on a failure that a single test explains. The gap would differ with more components.
- *Useful* includes the finding that the scenario fails with every component nominal. The subset *a component repair explains it* leaves those failures out.
- A supported finding is a contributing factor in simulation, not proof of a sole cause.
