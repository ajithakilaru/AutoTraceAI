# Release evaluation

Generated file; every number was measured by the command below. The test dataset is new and was not used to train, select or tune anything.

Command: `uv run autotrace-ai release-benchmark`

Package 0.1.1, HighwayEnv 1.12.2.

## Reproducibility

72 of 72 runs gave the same telemetry, verdict and metrics in two separate processes. The runs are every example scenario with every example fault. The comparison leaves out one field, the time stamp of the run.

Digest over all runs: `3ba7f616ce1880825447ad0c9dc48090781037c65af14d6e9b8d5653ae22cbbc`

Wall time: 220 s.

## Data

| Use | Dataset | Seed | Runs | Verdicts | Failures per type | Version |
|---|---|---|---|---|---|---|
| training | `large_v1` | 27182 | 1998 | fail 792, pass 1206 | cut_in 430, emergency_braking 276, stop_and_go 86 | 0.1.0 |
| test | `release_test_v1` | 20261231 | 540 | fail 228, pass 312 | cut_in 133, emergency_braking 74, stop_and_go 21 | 0.1.1 |

- Test scenarios that also occur in another recipe of the project: `large_v1` 0, `initial_v1` 0, `sample_v1` 0, `strategy_test_v1` 0.
- Of 333 groups of related training scenarios, 0 are in more than one partition.
- Recipe hashes: training `cc036d8e13440c895c89437ff7ddd9ffec6ae2fe97ae9ac7c8f2c3c4db624350`, test `70d92e2ea7e4c7233823eac9014c4dd8b17b76edd70daea5ecd2e6aa94b160b8`.

Wall time: 52 s.

## Failure clustering

| Features | Method | Failures | Clusters | Noise | Silhouette | Fault ARI | Fault NMI | Fault purity | Scenario ARI | Stability |
|---|---|---|---|---|---|---|---|---|---|---|
| restricted | kmeans | 228 | 2 | 0.0% | 0.855 | -0.003 | 0.002 | 0.307 | -0.056 | 1.000 |
| restricted | hdbscan | 228 | 8 | 5.7% | 0.642 | 0.185 | 0.349 | 0.577 | 0.134 | 0.919 |
| assisted | kmeans | 228 | 2 | 0.0% | 0.843 | -0.003 | 0.002 | 0.307 | -0.056 | 1.000 |
| assisted | hdbscan | 228 | 7 | 19.3% | 0.612 | 0.138 | 0.274 | 0.495 | 0.360 | 0.479 |

Settings were selected on development and validation failures. K-Means predicts the test failures. HDBSCAN cannot predict, so it clusters them together with the others; its settings, but not its clusters, are independent of the test data. An adjusted Rand index (ARI) of 0 is chance and 1 is perfect agreement.

Wall time: 191 s.

## Blind diagnosis

Trained on 465 development failures, model `e26e5ee15f555003dbf243a70024030a4aaf80e26d8f2a94cd5cc10a68c12e2b`.

| Method | Failures | Number | First hypothesis correct | 95% interval | Balanced accuracy | In first two |
|---|---|---|---|---|---|---|
| supervised | all failures | 228 | 86.0% | 80.7% to 91.2% | 86.4% | 93.4% |
| supervised | fault made the difference | 57 | 98.2% | 94.7% to 100.0% | 97.0% | 98.2% |
| supervised | scenario type cut_in | 133 | 77.4% | 68.9% to 85.2% | 75.3% | 89.5% |
| supervised | scenario type emergency_braking | 74 | 97.3% | 93.1% to 100.0% | 96.9% | 98.6% |
| supervised | scenario type stop_and_go | 21 | 100.0% | 100.0% to 100.0% | 100.0% | 100.0% |
| label_free | all failures | 228 | 64.9% | 60.0% to 70.5% | 63.8% | 88.2% |
| label_free | fault made the difference | 57 | 78.9% | 69.2% to 87.9% | 84.1% | 89.5% |
| label_free | scenario type cut_in | 133 | 56.4% | 49.6% to 62.6% | 51.2% | 85.0% |
| label_free | scenario type emergency_braking | 74 | 71.6% | 61.8% to 81.1% | 72.8% | 91.9% |
| label_free | scenario type stop_and_go | 21 | 95.2% | 85.7% to 100.0% | 97.5% | 95.2% |

Wall time: 36 s.

## Counterfactual strategies with equal budgets

341 failures out of 720 fresh runs. Every strategy gets the same failures and the same number of simulations, the reproduction of the failure included. The columns show the share of failures with a supported finding within that budget, with 95% intervals.

| Strategy | Mean tests | Budget 2 | Budget 3 | Budget 4 | Budget 5 |
|---|---|---|---|---|---|
| `random` | 3.15 (2.95 to 3.36) | 22.1% (20.7% to 23.3%) | 43.5% (40.9% to 45.8%) | 64.1% (60.6% to 67.5%) | 84.2% (79.5% to 88.6%) |
| `rule_guided` | 3.47 (3.20 to 3.74) | 30.5% (23.9% to 37.3%) | 32.0% (25.1% to 39.5%) | 32.6% (25.6% to 40.1%) | 84.2% (79.5% to 88.6%) |
| `rule_suspicion` | 2.36 (2.11 to 2.61) | 59.5% (54.3% to 65.2%) | 71.6% (66.6% to 77.0%) | 75.1% (69.8% to 80.6%) | 84.2% (79.5% to 88.6%) |
| `fixed_order` | 2.43 (2.16 to 2.72) | 51.9% (43.8% to 59.3%) | 70.1% (63.7% to 76.3%) | 79.8% (74.5% to 84.8%) | 84.2% (79.5% to 88.6%) |
| `order_per_type` | 2.29 (2.01 to 2.58) | 63.9% (56.5% to 70.9%) | 73.9% (67.7% to 79.8%) | 78.6% (72.9% to 83.7%) | 84.2% (79.5% to 88.6%) |
| `ml_diagnosis` | 2.49 (2.25 to 2.75) | 54.3% (48.4% to 60.5%) | 66.0% (60.8% to 71.6%) | 72.4% (67.5% to 77.4%) | 84.2% (79.5% to 88.6%) |
| `ml_outcome` | 1.95 (1.69 to 2.23) | 79.5% (74.1% to 84.6%) | 83.9% (79.0% to 88.4%) | 84.2% (79.5% to 88.6%) | 84.2% (79.5% to 88.6%) |
| `best_possible` | 1.89 (1.63 to 2.17) | 84.2% (79.5% to 88.6%) | 84.2% (79.5% to 88.6%) | 84.2% (79.5% to 88.6%) | 84.2% (79.5% to 88.6%) |

- `ml_outcome` against the best rule on development data, `order_per_type`: -0.34 tests per failure (95% interval -0.48 to -0.22).
- `best_possible` knows the answer. It is a bound, not a strategy.
- The table replays the order of tests on recorded outcomes. As a check, the engine itself ran 12 failures with each budget: 48 of 48 results agree, and 0 exceeded the budget.

Wall time: 1646 s.

## Scenario minimization

Fresh failures, each from another base scenario, with six added background vehicles and at most 30 simulations. The added vehicles drive in lanes that the ego never uses, so removing them is an easy task by construction. *Same failure again* counts results that were read back from JSON and simulated in a new simulator with the same failure mode, violated requirements and vehicle.

| Scenario type | Failures | Same failure again | 1-minimal | Mean complexity | Mean reduction | Mean simulations |
|---|---|---|---|---|---|---|
| cut_in | 12 | 12 | 12 | 12.0 to 3.0 | 75% | 5.0 |
| emergency_braking | 12 | 12 | 12 | 11.0 to 1.0 | 91% | 3.0 |
| stop_and_go | 12 | 12 | 12 | 13.0 to 2.7 | 79% | 4.2 |
| all | 36 | 36 | 36 | 12.0 to 2.2 | 82% | 4.1 |

Cases where the claim of the minimizer and this check differ: none.

Wall time: 317 s.

## Investigation agent

Fixed rules, without a language model. The rules were corrected after the first run of `evaluation_v1`, so its score is not independent. The paraphrases were never used to improve them.

| Questions | All expectations met | Tool selection | Citations valid | Numbers consistent | Unsupported claims | Within budget |
|---|---|---|---|---|---|---|
| `evaluation_v1` | 39 of 39 | 100.0% | 100.0% | 100.0% | 0.0% | 100.0% |
| `evaluation_paraphrases_v1` | 1 of 15 | 13.3% | 100.0% | 100.0% | 0.0% | 100.0% |

Regression suite with `acc_v1_2`: 9 of 9 cases satisfied.

Wall time: 111 s.

## Runtime and memory

Intel64 Family 6 Model 78 Stepping 3, GenuineIntel, 4 logical CPUs, Windows 10, Python 3.11.16. One process. Medians over 72 simulations and 15 failures, with the 5th to 95th percentile.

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

Wall time: 96 s.
