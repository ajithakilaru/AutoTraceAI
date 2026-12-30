# Diagnosis benchmark

Which component malfunctioned in a failed run, ranked from public telemetry features. The supervised model learned from the fault labels of development failures only. Validation and evaluation labels were read only to score the stored diagnoses.

Every diagnosis is a **hypothesis**. Naming the component that carried a fault does not show that the fault caused the failure; that needs a counterfactual run.

- Dataset: `large_v1`, seed 27182, configuration hash `cc036d8e13440c895c89437ff7ddd9ffec6ae2fe97ae9ac7c8f2c3c4db624350`
- Command: `uv run autotrace-ai train-diagnosis --dataset large_v1`
- Command: `uv run autotrace-ai diagnose --dataset large_v1`
- Command: `uv run autotrace-ai score-diagnosis --dataset large_v1`
- Source hash, supervised: `e26e5ee15f555003dbf243a70024030a4aaf80e26d8f2a94cd5cc10a68c12e2b`
- Source hash, label_free: `3d2c054be6955a68ee8fb65417d4331852ae5a23da9339df0f167f4ae2fe727b`
- Intervals: 95%, 2000 bootstrap samples of base scenarios, seed 0

Methods:

- `supervised`: logistic regression on the restricted features.
- `label_free`: compares linked features with passing development runs; no labels.
- `scenario_type_only`: always names the commonest development mechanism of the scenario type. It shows what the scenario type alone gives away.

## Validation partition

| Method | Failures | Runs | First correct | 95% interval | Balanced accuracy | In first two |
|---|---|---:|---:|---:|---:|---:|
| supervised | all failures | 164 | 86.6% | 78.7% to 93.9% | 86.4% | 92.7% |
| supervised | fault made the difference | 34 | 100.0% | 100.0% to 100.0% | 100.0% | 100.0% |
| supervised | scenario type cut_in | 97 | 77.3% | 65.0% to 88.4% | 74.9% | 87.6% |
| supervised | scenario type emergency_braking | 49 | 100.0% | 100.0% to 100.0% | 100.0% | 100.0% |
| supervised | scenario type stop_and_go | 18 | 100.0% | 100.0% to 100.0% | 100.0% | 100.0% |
| label_free | all failures | 164 | 65.9% | 59.6% to 73.1% | 62.7% | 87.8% |
| label_free | fault made the difference | 34 | 97.1% | 90.0% to 100.0% | 93.3% | 97.1% |
| label_free | scenario type cut_in | 97 | 52.6% | 45.7% to 59.8% | 45.5% | 82.5% |
| label_free | scenario type emergency_braking | 49 | 79.6% | 71.7% to 88.6% | 75.3% | 93.9% |
| label_free | scenario type stop_and_go | 18 | 100.0% | 100.0% to 100.0% | 100.0% | 100.0% |
| scenario_type_only | all failures | 164 | 37.8% | 31.9% to 44.5% | 33.6% | n/a |
| scenario_type_only | fault made the difference | 34 | 73.5% | 57.6% to 87.9% | 57.7% | n/a |
| scenario_type_only | scenario type cut_in | 97 | 33.0% | 32.1% to 33.3% | 25.0% | n/a |
| scenario_type_only | scenario type emergency_braking | 49 | 24.5% | 12.7% to 38.1% | 25.0% | n/a |
| scenario_type_only | scenario type stop_and_go | 18 | 100.0% | 100.0% to 100.0% | 100.0% | n/a |

First hypothesis of `supervised` per true mechanism, all failures:

| Injected on | brake_actuation | distance_sensing | relative_speed_sensing | no_component | Recall | Precision |
|---|---:|---:|---:|---:|---:|---:|
| brake_actuation | 31 | 1 | 0 | 5 | 83.8% | 100.0% |
| distance_sensing | 0 | 39 | 0 | 10 | 79.6% | 92.9% |
| relative_speed_sensing | 0 | 0 | 25 | 4 | 86.2% | 100.0% |
| no_component | 0 | 2 | 0 | 47 | 95.9% | 71.2% |

First hypothesis of `label_free` per true mechanism, all failures:

| Injected on | brake_actuation | distance_sensing | relative_speed_sensing | no_component | Recall | Precision |
|---|---:|---:|---:|---:|---:|---:|
| brake_actuation | 27 | 0 | 0 | 10 | 73.0% | 100.0% |
| distance_sensing | 0 | 24 | 0 | 25 | 49.0% | 72.7% |
| relative_speed_sensing | 0 | 9 | 9 | 11 | 31.0% | 90.0% |
| no_component | 0 | 0 | 1 | 48 | 98.0% | 51.1% |

## Evaluation partition

| Method | Failures | Runs | First correct | 95% interval | Balanced accuracy | In first two |
|---|---|---:|---:|---:|---:|---:|
| supervised | all failures | 163 | 82.2% | 73.4% to 90.9% | 82.0% | 92.6% |
| supervised | fault made the difference | 44 | 100.0% | 100.0% to 100.0% | 100.0% | 100.0% |
| supervised | scenario type cut_in | 77 | 62.3% | 49.3% to 75.6% | 58.8% | 84.4% |
| supervised | scenario type emergency_braking | 66 | 100.0% | 100.0% to 100.0% | 100.0% | 100.0% |
| supervised | scenario type stop_and_go | 20 | 100.0% | 100.0% to 100.0% | 100.0% | 100.0% |
| label_free | all failures | 163 | 66.3% | 59.3% to 74.3% | 65.2% | 84.7% |
| label_free | fault made the difference | 44 | 88.6% | 78.8% to 97.5% | 88.0% | 93.2% |
| label_free | scenario type cut_in | 77 | 50.6% | 41.4% to 62.2% | 44.0% | 76.6% |
| label_free | scenario type emergency_braking | 66 | 74.2% | 67.2% to 82.3% | 71.4% | 89.4% |
| label_free | scenario type stop_and_go | 20 | 100.0% | 100.0% to 100.0% | 100.0% | 100.0% |
| scenario_type_only | all failures | 163 | 38.7% | 33.3% to 44.9% | 36.9% | n/a |
| scenario_type_only | fault made the difference | 44 | 63.6% | 49.0% to 79.1% | 55.7% | n/a |
| scenario_type_only | scenario type cut_in | 77 | 32.5% | 30.8% to 33.3% | 25.0% | n/a |
| scenario_type_only | scenario type emergency_braking | 66 | 27.3% | 19.7% to 35.6% | 25.0% | n/a |
| scenario_type_only | scenario type stop_and_go | 20 | 100.0% | 100.0% to 100.0% | 100.0% | n/a |

First hypothesis of `supervised` per true mechanism, all failures:

| Injected on | brake_actuation | distance_sensing | relative_speed_sensing | no_component | Recall | Precision |
|---|---:|---:|---:|---:|---:|---:|
| brake_actuation | 30 | 4 | 0 | 3 | 81.1% | 100.0% |
| distance_sensing | 0 | 38 | 1 | 10 | 77.6% | 82.6% |
| relative_speed_sensing | 0 | 1 | 26 | 7 | 76.5% | 96.3% |
| no_component | 0 | 3 | 0 | 40 | 93.0% | 66.7% |

First hypothesis of `label_free` per true mechanism, all failures:

| Injected on | brake_actuation | distance_sensing | relative_speed_sensing | no_component | Recall | Precision |
|---|---:|---:|---:|---:|---:|---:|
| brake_actuation | 29 | 0 | 0 | 8 | 78.4% | 100.0% |
| distance_sensing | 0 | 26 | 1 | 22 | 53.1% | 83.9% |
| relative_speed_sensing | 0 | 5 | 10 | 19 | 29.4% | 90.9% |
| no_component | 0 | 0 | 0 | 43 | 100.0% | 46.7% |

## Reading the results

- Balanced accuracy is the mean recall over the mechanisms present; naming one of four mechanisms every time gives 25%.
- *Fault made the difference* holds faulty runs whose scenario passes without the fault. There the injected component is the relevant one.
- Runs of the same scenario share a group, which would give information away. No method uses it: each run is diagnosed on its own.
- Training and scoring use the same simulator, fault generators and clean signals, so expect lower numbers elsewhere. The features were designed by someone who knew the fault families.
- In some cut-in runs the sensor never detects the vehicle that collides with the ego (see `docs/limitations.md`). Those failures cannot be told apart from public data.
