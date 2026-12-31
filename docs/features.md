# Exploratory analysis and feature engineering

This document covers the first part of Phase 8:

- the exploratory analysis of the generated datasets;
- the reusable, versioned feature extraction in `src/autotrace_ai/ml/`;
- the rules that keep fault labels out of the features;
- what the data showed, and its data-quality limits.

Every feature, with its unit, definition, interpretation, availability outside
simulation and missing-value rule, is listed in [feature_catalog.md](feature_catalog.md),
which is generated from the code. Diagnosis models and their evaluation are the second
part of Phase 8 and do not exist yet.

## Commands

```bash
uv run autotrace-ai extract-features --dataset large_v1             # restricted features
uv run autotrace-ai extract-features --dataset large_v1 --assisted  # also simulator-assisted
uv run python notebooks/run_notebooks.py                            # re-execute the notebooks
uv run python -m autotrace_ai.ml.catalog                            # regenerate feature_catalog.md
```

`extract-features` re-uses a stored table when its manifest matches the current feature
specification and the dataset's runs; `--recompute` forces a new extraction. The
notebooks read `data/store` (dataset `large_v1`, generated with
`uv run autotrace-ai generate-dataset configs/datasets/large_v1.json --allow-large`) and
fall back to the committed 18-run sample when that store does not exist.

## Modules

| Module | Blind | Purpose |
|---|---|---|
| `ml.signals` | yes | A run's public signals as numpy arrays, missing values as NaN. |
| `ml.events` | yes | The anchor event of a scenario and event-aligned windows. |
| `ml.features` | yes | The feature registry (`FEATURES`) and the restricted features. |
| `ml.pipeline` | yes | Versioned feature tables with manifests, cached in the store. |
| `ml.preprocessing` | yes | Imputation and scaling fitted on development rows; grouped folds. |
| `ml.catalog` | yes | Renders `docs/feature_catalog.md`. |
| `ml.assisted` | **no** | Simulator-assisted features from true kinematics. |
| `datasets.analysis` | no | Analysis tables joining public data with labels, for notebooks only. |

"Blind" modules read the public half of a store only. `tests/integration/test_boundary.py` checks
this, in three ways:

- they import nothing from `ground_truth`, `faults`, `safety`, `telemetry`,
  `storage.private`, `datasets`, `cli` or `ml.assisted`;
- importing them loads none of those modules;
- no `ml` module, `ml.assisted` included, mentions the ground-truth catalog, the signal
  or vehicle traces, or the fault-layer columns.

## Two feature sets

| | Restricted diagnostic features | Simulator-assisted features |
|---|---|---|
| Count | 33 | 12 |
| Computed from | public telemetry: measured ego speed and acceleration, the observation (lead gap and relative speed), the command, the controller status; and the public scenario script | the true clearance, true relative velocity and true accelerations of the run's telemetry table, plus the observation |
| Available outside simulation | on-board log (28 features); proving ground only for the 5 event-aligned features, which need scripted event times | no |
| Stored in | `<store>/public/features/<dataset>/restricted-v<version>.parquet` | `<store>/ground_truth/features/<dataset>/assisted-v<version>.parquet` |
| Use | input of blind diagnosis | upper-bound reference and sanity check; never a diagnostic input |

The assisted safety features use the oracle's own functions. On the sample store they
equal the stored safety metrics exactly, and a test checks this.

### What is excluded, and how that is enforced

- **Fault labels and injected values.**
  - No feature or metadata column is computed from the fault type, fault code, delay,
    bias, activation time, intervention, restored components or run role.
  - The feature tables contain none of these columns.
  - The restricted extraction reads the public half only. A test runs it on a copy that
    has *only* the public half and gets an identical table.
- **Fault-layer signals.**
  - `ml.assisted` reads an explicit column list (`ASSISTED_COLUMNS`) of the telemetry
    table.
  - It never reads `ideal_distance_m`, `ideal_relative_velocity_mps` or
    `applied_acceleration_mps2`. These are the fault layer's own input and output, so
    their difference *is* the injected value.
  - A test records every Parquet read and checks the columns. Another deletes the
    ground-truth catalog, traces and signals, and gets the same table.
- **Outcome labels.**
  - Verdict, failure signature, collision flag and termination reason are not features.
  - Trace length (`sample_count`, `duration_s`) is kept as metadata only, because a
    short trace means a collision.
- **Repair settings.** Restoration interventions are never read. Generated runs
  publish an empty intervention anyway (ADR-037).

The assisted residual features are still close proxies of injected values: over the
development runs of `large_v1`, the mean observed-minus-true gap has a Spearman
correlation of **0.996** with the injected distance bias. That is why the whole assisted
set is simulation-only and stored with the ground truth.

The developer who chose the restricted features knows which fault families exist. The
consistency residuals (gap rate versus relative speed, command versus response) are
general signal-integrity checks, but they were chosen with the three faults in mind.
`docs/limitations.md` records this.

## Event-aligned windows

Runs differ in length, and the moment that matters falls at a different time in every
sampled scenario. `ml.events` aligns runs on the scenario's **anchor event**: the first
scripted event of a non-background actor that is either braking (a speed change to a
lower speed) or a lane change into the ego's lane. That is the lead's braking onset in
emergency braking and stop-and-go, and the cut-in vehicle's lane change in a cut-in.
Background traffic never anchors; a test checks this.

`event_window` cuts a run to a fixed grid from 2 s before to 6 s after the anchor (81
points at the 0.1 s control period). For each grid point it returns the aligned
channels and a `present` mask:

- **Variable lengths:** every run gives the same grid, whatever its length.
- **Early termination:** grid points after a collision are missing (NaN, not present),
  and `ended_in_window` is set. The last, shortened interval of a collision run is not
  on the grid and is not used.
- **Missing signals:** a lead value that was missing in the run stays NaN in the
  window.

The five `event_*` features use the same window. Outside simulation the scripted
anchor exists only on a proving ground; on public roads it would have to be detected
from perception.

## Versioning

- `FEATURE_PIPELINE_VERSION` (now `1.0.0`) is raised whenever a feature's value can
  change.
- The **specification hash** covers the version, the set's feature specifications
  (name, unit, availability, definition) and the `FeatureConfig` thresholds.
- Each table is written with a `FeatureTableManifest` that records:
  - the specification hash, settings and feature names;
  - the run count, any skipped runs (failed simulations) and a hash of the run IDs;
  - a content hash of the values;
  - the autotrace-ai, numpy, pandas, scikit-learn and pyarrow versions.
- A stored table is re-used only if its specification hash and run set match.
  Different versions are kept side by side, because the file name carries the version.

The thresholds in `FeatureConfig` are research assumptions chosen for these scenarios,
not standards:

- braking means at least 1.0 m/s², as a magnitude;
- the command residual is evaluated only above 0.5 m/s ego speed;
- the lag search goes up to 2.5 s and needs at least 20 sample pairs;
- the lag is not estimated if the gap rate's standard deviation is below 0.2 m/s;
- the event window runs from 2 s before the anchor to 6 s after it.

The TTC, headway and critical-TTC definitions come from the oracle's `eval_v1` settings.

## Preprocessing and grouping

`DevelopmentPreprocessor` imputes with the development median, adds a missingness
indicator for every feature that has NaN in the development rows (missingness is
informative here, as "no lead was ever observed" shows), and standardises:

- **Fit:** on development rows only. It has no option to fit on other rows, and it
  refuses a table whose base scenarios span partitions.
- **Transform:** validation and evaluation rows are only transformed.

Tests check that the fitted medians and means are the development statistics, and
that changing every validation and evaluation value leaves the fit unchanged.

`grouped_folds` splits the development rows into cross-validation folds with
scikit-learn's `GroupKFold` on `base_scenario_id`. All variants, seeds and paired runs
of a base scenario stay on one side of every fold, as they do across the dataset's
partitions (ADR-037).

## Notebooks

- **[01_dataset_exploration](../notebooks/01_dataset_exploration.ipynb):**
  - verdicts, faults and severities, scenario families and partitions;
  - trace lengths, missing values, class balance;
  - physical inputs against safety metrics.
- **[02_failure_distribution](../notebooks/02_failure_distribution.ipynb):**
  - fail rates and failure modes;
  - paired outcomes and severity response;
  - nominal failures;
  - representative and event-aligned time series.
- **[03_feature_analysis](../notebooks/03_feature_analysis.ipynb):**
  - feature missingness and distributions by class;
  - univariate separability and correlations;
  - restricted against assisted features;
  - preprocessing.

The notebooks read labels through `datasets.analysis` for analysis only, joined after
extraction. They are committed executed, with outputs; `tests/unit/test_notebooks.py`
checks that, and that no notebook fits a scaler or imputer itself. The figures below
are written to `docs/figures/eda` from the large dataset.

## Findings on `large_v1`

All numbers come from the dataset generated by
`uv run autotrace-ai generate-dataset configs/datasets/large_v1.json --allow-large`:

- **Dataset:** seed 27182, recipe hash `cc036d8e13440c89`, 1,998 runs.
- **Feature tables:**
  - restricted: specification hash `7502699cac1dc76c`, content hash `ba051b01f9e90919`;
  - assisted: specification hash `b8feab64533c40c8`, content hash `fd7d31410990b98c`.

The statistics are descriptive. The univariate AUCs are not a trained model and not an
evaluation result.

### Outcomes, faults and families

- **Runs:** 1,998 runs from 333 base scenarios. 0 simulation failures, 0 invalid runs.
- **Verdicts:** 1,206 PASS (60.4%) and 792 FAIL (39.6%).
- **Fault classes:** 666 nominal runs and 444 per fault type. Each type gets 148 runs
  per scenario type.
- **Severities:**
  - F01 braking delay: 0.2–1.5 s;
  - F02 distance bias: −9.9 to +10 m, about three quarters of them positive;
  - F03 relative-speed delay: 0.2–2.0 s;
  - activation between 0 and 2 s.
- **Partitions:** 201 / 66 / 66 base scenarios (1,206 / 396 / 396 runs), balanced by
  scenario type. No base scenario is in two partitions.

![Verdicts](figures/eda/verdicts.png)

Fail rate by fault class and scenario type:

| | Emergency braking | Cut-in | Stop-and-go |
|---|---|---|---|
| Nominal | 31.1% | 63.1% | 0.0% |
| F01 braking delay | 56.8% | 70.3% | 0.0% |
| F02 distance bias | 41.9% | 62.2% | 58.1% |
| F03 relative-speed delay | 41.2% | 63.5% | 0.0% |

- **Stop-and-go:** all 86 failures come from the distance bias.
- **Cut-in:** the fault adds little to an already high nominal fail rate.
- **Paired runs (same scenario with and without the fault), when the nominal run
  passes, the faulty run fails in:**
  - F01: 66 of 304 pairs (21.7%);
  - F02: 114 of 304 (37.5%);
  - F03: 45 of 306 (14.7%).
- **Distance-bias sign:** every F02 failure in those pairs has a positive bias (114 of
  227); none of the 77 negative biases fails.
- **Severity:** fail rates rise with severity for F01 and F03.

![Severity response](figures/eda/severity_response.png)

### Physical inputs and safety metrics (nominal runs)

These are Spearman correlations between sampled parameters and the oracle's metrics.
They are descriptive only: the feasibility constraints correlate the inputs with each
other, so none of them is a causal effect.

- **Cut-in:** speed difference against minimum TTC: −0.79.
- **Emergency braking:**
  - lead deceleration against minimum clearance: +0.74;
  - ego speed against minimum TTC: +0.49.
- **Stop-and-go:** initial gap against minimum headway: +0.85.

![Inputs against minimum TTC](figures/eda/inputs_vs_min_ttc.png)

### Trace lengths, missing values and class balance

- **Trace lengths:** runs last the full scenario (201 samples, or 401 for stop-and-go)
  unless they collide. The 259 collision runs:
  - cut-in: 128 runs, 37–73 samples;
  - emergency braking: 64 runs;
  - stop-and-go: 67 runs.
- **Missing lead:** 72 runs (3.6%) never observe a lead.
  - All are cut-ins that collide.
  - They are all three runs of 24 scenario variants, nominal and faulty alike.
  - The cut-in vehicle hits the ego during its lane change, before the lane-based
    sensor reports it as the lead. Those variants have larger speed differences
    (median 6.1 against 3.3 m/s) and smaller gaps.
  - Every observed-distance feature of these runs is NaN, which is the most common
    reason for missing features.
- **Feature NaN rates:** at most 6.3% for restricted features (`relative_speed_lag_s`)
  and 7.2% for assisted ones (`true_brake_response_time_s`, no braking stimulus).
- **Class balance:**
  - verdict: 60/40;
  - share of failing runs by fault class: nominal 26.4%, F01 23.7%, F02 30.3%, F03
    19.6%;
  - the smallest cells are failing runs per partition, scenario type and fault: as few
    as 9 (validation, emergency braking, F03), and stop-and-go has failing runs of F02
    only.

![Trace lengths](figures/eda/trace_lengths.png)

### What failing runs look like

![Representative runs](figures/eda/representative_runs.png)

![Event-aligned emergency braking](figures/eda/event_aligned_emergency_braking.png)

- **F01 braking delay:** the measured deceleration lags the braking command by the
  delay.
- **F02 distance bias:** the observed gap jumps at activation and then runs parallel to
  the true clearance.
- **F03 relative-speed delay:** the controller reacts late to the lead's braking, then
  brakes harder (AEB).

### Feature analysis

- **F01 (braking delay):** `brake_response_delay_s` separates it from all other classes
  perfectly on the development runs (one-vs-rest AUC 1.000), and so does
  `brake_command_residual_rms_mps2`. See the first data-quality limitation for why.
- **F03 (relative-speed delay):**
  - `relative_speed_lag_s` (AUC 0.943), median 1.0 s for F03 against 0 otherwise;
  - `distance_rate_residual_rms_mps` (0.853);
  - `distance_rate_residual_median_abs_mps` (0.849).
- **F02 (distance bias):**
  - `distance_rate_residual_max_abs_mps` (0.781), median 41 m/s for F02 against
    0.09 m/s for nominal runs;
  - this weaker separation has three causes: a bias activated before the lead appears
    leaves no jump, a new lead in a cut-in also jumps, and a constant bias is invisible
    to rate checks.
- **Redundant pairs:** 9 pairs of restricted features have |ρ| ≥ 0.9, for example
  `ego_max_deceleration_mps2` and `event_max_deceleration_mps2` (0.984).
- **Preprocessing:** fitted on 1,206 development runs. It gives 46 columns: 33 features
  and 13 missingness indicators.
- **Extraction time:**
  - restricted: 177 s for 1,998 runs (0.09 s per run), 0.39 MB;
  - assisted: 242 s (0.12 s per run), 0.17 MB;
  - a cached table is read in about 1 s.

![Feature distributions](figures/eda/feature_distributions.png)

![Feature correlations](figures/eda/feature_correlations.png)

![Restricted against assisted](figures/eda/restricted_vs_assisted.png)

### Data-quality limitations found

1. **Ideal actuation.** In every run without a braking delay, the measured
   acceleration equals the previous command while moving, up to floating-point
   rounding (largest residual 4×10⁻¹⁴ m/s²), because HighwayEnv applies the commanded
   acceleration directly. A braking delay therefore leaves a
   perfect fingerprint (AUC 1.000). Real actuators have lag and noise, so this
   separability is far higher than it would be on a vehicle.
2. **Borderline nominal failures.** All 69 nominal emergency-braking failures are TTC
   violations with a minimum TTC between 1.375 and 1.499 s. That is just under the
   1.5 s requirement, which equals the controller's own AEB trigger. Across all faults,
   118 of the 276 emergency-braking failures lie in [1.3, 1.5) s. Pass and fail near
   the threshold are nearly arbitrary, so the verdict label is noisy there.
3. **Undiagnosable cut-in collisions.** In 72 runs (24 variants) the sensor never sees
   the vehicle that hits the ego. The fault plays no part in their outcome, and no
   controller-accessible feature can explain it.
4. **Hard cut-ins.** 63% of nominal cut-in runs fail. For cut-ins the sampled
   parameter space is mostly beyond the controller, so failures there say little about
   faults.
5. **Too few stop-and-go failures to learn from.** Stop-and-go fails only with a
   distance bias, so a model can learn "stop-and-go failure means F02" from the
   scenario type alone.
6. **Clean signals.** There is no sensor noise, dropout or latency except the injected
   faults, so residual features are near zero in nominal runs. That is optimistic for
   any real application.
7. **Lead identity is not observed.** The observation carries no lead identifier, so a
   lead change in a cut-in looks like a distance jump. The rate residuals cannot tell
   the two apart.
