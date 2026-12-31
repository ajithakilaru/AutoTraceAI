# Experiment store and synthetic datasets

Phase 7 stores runs on disk and generates datasets of paired nominal and faulty
experiments. A dataset is described by a **recipe** (`configs/datasets/*.json`). The
recipe sets how scenarios are sampled, how many variants each gets, which faults are
injected, how the base scenarios are split into partitions, and the seed that fixes all
of it. Runs go into an **experiment store**: a directory with a public half and a
ground-truth half that never share a file.

Everything here is simulation-only research tooling. The faults are synthetic research
constructs (see [faults.md](faults.md)), and the controllers are not production driving
software. The parameter ranges and thresholds below are project-specific choices, not
taken from any standard or naturalistic data.

## Commands

```bash
# Generate (or resume) the ~100-run initial dataset into data/store (git-ignored).
uv run autotrace-ai generate-dataset configs/datasets/initial_v1.json

# Summary statistics, integrity checks and the re-read of every trace digest.
uv run autotrace-ai dataset-summary --validate --deep

# Run in batches: at most 25 runs per call; calling again continues.
uv run autotrace-ai generate-dataset configs/datasets/initial_v1.json --max-runs 25

# Other options.
uv run autotrace-ai generate-dataset RECIPE --store DIR --quiet
uv run autotrace-ai generate-dataset RECIPE --retry-failed   # re-run failed simulations
uv run autotrace-ai generate-dataset RECIPE --allow-large    # plans above 500 runs
uv run autotrace-ai dataset-summary --store DIR --dataset NAME
```

`generate-dataset` exits with 0 when every executed run finished. It exits with 1 when
a simulation failed (the run is then recorded as invalid). It exits with 2 for:

- an unreadable recipe;
- a different recipe under an existing name;
- other oracle settings than the store's;
- a plan above 500 runs without `--allow-large`.

`dataset-summary --validate` exits with 1 if it finds a problem.

Both commands are operator tools of the execution layer. Their output shows fault
distributions and is ground truth, so it must not be given to a blind diagnosis.

## Store layout

```text
<store>/
    public/                            readable by blind diagnosis
        catalog.duckdb                 scenarios, runs, signatures, datasets, investigations
        telemetry/<run_id>.parquet     public telemetry, one row per control step
        manifests/<dataset>.json       public dataset manifest
    ground_truth/                      execution layer and offline scoring only
        ground_truth.duckdb            fault labels, evaluations, recipes, plans, pairs
        telemetry/<run_id>.parquet     telemetry table: true and observed signals
        traces/<run_id>.parquet        true state of every vehicle per control step
        signals/<run_id>.parquet       true/perceived observation, commanded/applied action
        manifests/<dataset>.json       recipe, recipe hash and dataset digest
```

The public half can be copied or shared on its own. The catalogs store paths relative to
the store root, with forward slashes, so a store can move between machines and
operating systems. Parquet files are zstd-compressed and written atomically: first to a
temporary name, then renamed into place.

Blind code may import `storage.public` and its helper modules (`catalog`, `columns`,
`layout`, `parquet`). `tests/integration/test_boundary.py` checks that none of them imports ground
truth, and that importing `storage.public` loads no ground-truth module. Only the
execution layer (`storage.private`, `datasets`, `cli.py`) may import fault labels.

## Database schema

### Public catalog (`public/catalog.duckdb`)

| Table | Key | Columns |
|---|---|---|
| `store_info` | `key` | The store's oracle settings: `oracle_config_name`, `oracle_config_hash`, `requirement_set_name`, `requirement_set_hash`. |
| `base_scenarios` | `base_scenario_id` | `scenario_type`, `sampling_method`, `parameters_json` (the sampled point, every key with a unit suffix). |
| `scenarios` | `scenario_hash` | `base_scenario_id`, `variant_index`, `scenario_type`, `name`, `seed`, `controller_name`, `controller_hash`, `duration_s`, `scenario_json`. |
| `runs` | `run_id` | `scenario_hash`, `scenario_type`, `seed`, `controller_name`, `controller_hash`, `simulator_name`, `simulator_version`, `autotrace_version`, `dependency_versions_json`, `intervention_json`, `execution_status`, `error`, `termination_reason`, `collision_time_s`, `sample_count`, `verdict`, `telemetry_path`, `created_at_utc`, `metadata_json`. |
| `failure_signatures` | `run_id` | `scenario_hash`, `failure_mode`, `first_violation_time_s`, `affected_actor_id`, `violated_requirement_ids`, `signature_json`. One row for each run with a FAIL verdict. |
| `datasets` | `name` | `created_at_utc`, `run_count`, `manifest_json`. |
| `dataset_partitions` | `dataset`, `base_scenario_id` | `partition`. |
| `dataset_runs` | `dataset`, `run_id` | `base_scenario_id`, `partition`. |
| `investigations` | `investigation_id` | `target_run_id`, `created_at_utc`, `finding_status`, `hypothesis`, `record_json`. |
| `counterfactual_experiments` | `experiment_id` | `investigation_id`, `original_run_id`, `counterfactual_run_id`, `created_at_utc`, `record_json`. |

`investigations` and `counterfactual_experiments` hold the `Investigation` and
`CounterfactualExperiment` records (see [data_dictionary.md](data_dictionary.md)).
Phase 7 only creates and tests them. Diagnosis (Phase 8) and counterfactual validation
(Phase 9) fill them. A finding's status is one of `hypothesis`,
`supported_contributing_factor`, `not_supported` or `inconclusive`.

The `runs` row records every item the phase asks for:

- the run identifier;
- the scenario hash, which covers the seed and the controller tuning;
- the seed;
- the controller name and hash;
- the simulator name and version;
- the package and dependency versions;
- the execution status (`completed` or `simulation_failed`).

### Ground-truth catalog (`ground_truth/ground_truth.duckdb`)

| Table | Key | Columns |
|---|---|---|
| `labels` | `run_id`, unique `run_key` | `experiment_hash`, `scenario_hash`, `fault_type`, `fault_code`, `delay_s`, `bias_m`, `activation_time_s`, `restored_components`, `label_json`. |
| `run_records` | `run_id` | `execution_status`, `trace_digest`, `sample_count`, `sampling_period_s`, `physics_time_step_s`, `telemetry_table_path`, `trace_path`, `signals_path`, `wall_time_s`, `error`. |
| `evaluations` | `run_id` | `config_name`, `config_hash`, `verdict`, `first_violation_time_s`, `collision`, `collision_time_s`, `collision_actor_id`, a value column and a `_status` column per metric (`min_distance_m`, `min_time_to_collision_s`, `min_time_headway_s`, `max_brake_response_time_s`, `max_deceleration_mps2`, `max_jerk_mps3`, `time_below_critical_ttc_s`), `invalid_reasons`, `evaluation_json`. |
| `requirement_results` | `run_id`, `requirement_id` | `metric`, `status`, `threshold`, `value`, `unit`, `first_violation_time_s`, `actor_id`. |
| `datasets` | `name` | `config_hash`, `seed`, `created_at_utc`, `config_json` (the recipe). |
| `plan` | `dataset`, `plan_index` | `execution_order`, `run_key`, `run_id`, `base_scenario_id`, `variant_index`, `role` (`nominal`, `faulty`, `restored`), `scenario_hash`, `fault_json`, `intervention_json`, `status` (`pending`, `completed`, `failed`), `reused`, `wall_time_s`. |
| `pairs` | `dataset`, `pair_index` | `nominal_run_id`, `faulty_run_id`, `restored_run_id`. |

### Parquet files

| File | Columns |
|---|---|
| `public/telemetry/<run_id>.parquet` | `run_id` and every `TelemetrySample` field. Nested fields are joined with `__`, for example `ego__speed_mps` and `lead__distance_m`. |
| `ground_truth/telemetry/<run_id>.parquet` | `run_id` and every `TelemetryRow` field. |
| `ground_truth/traces/<run_id>.parquet` | `run_id`, `step_index`, `time_s`, `collision`, `actor_index` (0 for the ego), and every `ActorState` field. One row per vehicle and control step. |
| `ground_truth/signals/<run_id>.parquet` | `run_id` and the flattened `SignalSample`. |

Reading a file back gives a record equal to the one written. The tests compare the
public result, the telemetry table, the signal trace and the true-state trace. For the
trace they also compare its digest: `dataset-summary --validate --deep` recomputes
every trace digest from the Parquet files.

### Querying

DuckDB reads the Parquet files directly, so a query across runs does not load the runs
into Python:

```python
from pathlib import Path
from autotrace_ai.storage.public import PublicStore

with PublicStore(Path("data/store"), read_only=True) as store:
    rows = store.query_telemetry(
        "SELECT run_id, min(ego__speed_mps), max(ego__acceleration_mps2) "
        "FROM telemetry GROUP BY run_id"
    )
    failed = store.connection.execute(
        "SELECT r.run_id, s.failure_mode FROM runs r JOIN failure_signatures s USING (run_id)"
    ).fetchall()
```

## Identifiers, duplicates and provenance

- **Scenario hash**: SHA-256 of the scenario configuration, without its name and
  description. It covers the seed and the controller tuning.
- **Base scenario ID** (`eb_…`, `ci_…`, `sg_…`): a scenario-type code and 12 hex
  digits of a hash over the sampled point. The same point always gets the same
  identifier, whichever dataset draws it.
- **Run key** (private): SHA-256 over the scenario hash, the fault configuration, the
  intervention and the software versions. The versions are the package version, the
  Python minor version, and the versions of gymnasium, highway-env and numpy. Two runs
  with the same key would produce the same result.
- **Run ID**: `r` followed by 20 hex digits of a hash over the dataset seed and the
  run key. It is opaque: it does not reveal the fault, the role or the seed.

Duplicate simulations are avoided at three levels:

1. **Within a plan.** Entries with the same run key are planned once (counted as
   `duplicates removed`).
2. **Across datasets in a store.** A planned run whose key is already stored is
   re-used: it keeps its stored run ID, is marked completed, and is not simulated
   again.
3. **Repeating a call.** Generating a dataset again executes only the runs that are
   still pending. A different recipe under an existing name is refused.

## Sampling scenarios

Each recipe samples `base_scenarios_per_type` points for each scenario type, using one
of two methods:

- **Latin hypercube** (default): each parameter range is cut into as many strata as
  points, and each stratum is used exactly once.
- **Random**: independent uniform draws.

A point is accepted only if three things hold: the constraints below are met, the
builder produces a valid scenario, and the feasibility check
([simulation.md](simulation.md)) passes. With Latin hypercube sampling, a rejected
point is replaced by a constrained random draw. The stratification is therefore exact
only when nothing is rejected. The generation report counts rejected draws per
scenario type.

Values are rounded to 0.1. All ranges are project-specific research assumptions.

| Scenario | Parameter | Range |
|---|---|---|
| Emergency braking | `ego_speed_mps` (also the lead speed and the set speed) | 18 to 32 |
| | `initial_gap_m` | 25 to 70 |
| | `braking_start_s` | 3 to 8 |
| | `lead_deceleration_mps2` (the lead brakes to a standstill) | 4 to 9 |
| Cut-in (20 s) | `ego_speed_mps` (also the set speed) | 18 to 30 |
| | `speed_difference_mps` (the cutting-in vehicle is slower) | 1 to 8 |
| | `initial_gap_m` | 10 to 45 |
| | `lane_change_start_s`, `lane_change_duration_s` | 2 to 6, 2 to 4 |
| | `slow_down_delay_s` (after the lane change ends) | 0.5 to 4 |
| | `slow_down_mps`, `slow_down_rate_mps2` | 1 to 6, 1 to 3 |
| Stop-and-go (40 s, set speed 15 m/s, two stops) | `ego_speed_mps` (also the lead speed) | 8 to 14 |
| | `initial_gap_m` | 10 to 30 |
| | `first_stop_s`, `standstill_s`, `cruise_s` | 2 to 5, 2 to 6, 2 to 6 |
| | `lead_deceleration_mps2`, `lead_acceleration_mps2` | 1.5 to 3.5, 1 to 2 |
| | `resume_speed_mps` | 6 to 12 |

Constraints:

- `cut_in_ahead`: the cutting-in vehicle is still at least 5 m ahead when its lane
  change starts, assuming the ego keeps its speed.
- `cut_in_speeds`: its final speed is at least 3 m/s.
- `cut_in_timing`: its slow-down starts before the last 2 s of the scenario.
- `stop_and_go_timing`: the second pull-away starts at least 3 s before the end.

## Variants, faults and pairs

- **Variants.** Each base scenario gets `variants_per_base` variants. Variant 0 is the
  base point. The others move each parameter by up to `variant_jitter_percent` of its
  range and must pass the same checks. Every variant has its own scenario seed.
- **Runs per variant.** One nominal run, and `faults_per_variant` faulty runs of
  distinct fault types. Fault types rotate per scenario type, so each type is used
  equally often (to within one).
  - Severities are drawn uniformly from the recipe's ranges and rounded to 0.1.
  - F02 biases are positive with probability `positive_bias_percent`.
  - Activation times are uniform in [0, `max_activation_time_s`].
- **Pairs.** A faulty run is paired with the nominal run of the same variant: same
  scenario, same seed (FR-06 AC7). With `restoration_runs`, a third run keeps the fault
  but restores its component to nominal. Its true-state trace must equal the nominal
  run's, and a test checks this for every pair.
- **Public intervention.** Restoration runs are planned from ground truth: the component
  they restore names the fault. So the public catalog records an empty intervention for
  every generated run, and the planned intervention is kept in the private label only.
  Validation checks this.

## Partitions

Partitions hold base scenarios, not runs. A base scenario's variants, seeds, nominal,
faulty and restored runs all land in the same partition (development, validation or
held-out evaluation). So no scenario family is split between training and evaluation.

The split is computed per scenario type:

1. The base scenario IDs are sorted.
2. They are shuffled with a seeded generator.
3. They are cut by the largest-remainder method. Ties go to the earlier partition.
4. If there are enough base scenarios, a partition with a non-zero share gets at least
   one; the base scenario is taken from the largest partition.

Validation checks four things:

- every base scenario is in exactly one partition;
- every run is listed under its own base scenario's partition;
- no base scenario spans two partitions;
- the manifest's partitions are disjoint.

## Execution, interruption and resume

1. **Plan.** The recipe gives a plan: every planned run with its run key, run ID, role,
   fault and partition, and the pairs. The plan is registered in the ground-truth
   catalog before anything runs. Plans above 500 runs need `--allow-large`.
2. **Order.** Runs execute in a seeded shuffled order, so creation times do not reveal
   which run of a pair is nominal.
3. **Writes per run.**
   1. The Parquet files are written first, atomically.
   2. Then the public rows.
   3. Last, one ground-truth transaction stores the label, the evaluation, the
      requirement results and the run record, and marks the plan entry. Only this
      transaction marks the run as done.
4. **Resume.** After an interruption at any point, the interrupted run is still
   pending. The next call runs it again and overwrites its files and rows. Validation
   reports a run that has public records but a pending plan entry. A test interrupts a
   generation this way, resumes it, and gets the same dataset digest as an
   uninterrupted generation.
5. **Simulator failure.**
   - A simulator error is never hidden or replaced by synthetic data. The run is
     recorded with `execution_status = simulation_failed`, verdict `invalid` and the
     error text, and its plan entry is marked `failed`.
   - Failed runs are re-run only with `--retry-failed`.
6. **Manifests.** After each call:
   - the public manifest lists the base scenarios and executed runs of each partition;
   - the private record holds the recipe, its hash and the **dataset digest**: SHA-256
     over `run_id:trace_digest:verdict` of every planned run. Two stores generated from
     the same recipe have the same digest.

One store has one oracle setting and one requirement set (`store_info`), so verdicts
in a store are comparable and runs can be shared between datasets. Generating with
other settings into the same store is refused.

## Validation and summary

`validate_dataset` (and `dataset-summary --validate`) checks:

- the plan: no pending runs, unique run keys and run IDs;
- the partitions;
- the pairs: same scenario, nominal without fault, faulty with one, restored run
  matching;
- each executed run:
  - it has its public row, label, evaluation and record;
  - its label matches the plan;
  - its public and private verdicts agree;
  - it was judged by the store's oracle settings;
  - it has a failure signature exactly when its verdict is FAIL;
  - its files exist with the recorded row counts;
- the public catalog: no column names a fault, and no generated run publishes its
  intervention;
- with `--deep`: every trace digest is recomputed from its Parquet file.

The summary reports:

- counts by role, scenario type and fault;
- severity ranges;
- verdicts by fault and by scenario type;
- collisions by fault;
- failure modes;
- invalid runs with their reasons;
- partition sizes;
- runtime;
- storage, with linear estimates for 1,000 and 10,000 runs.

## Recipes

| Recipe | Seed | Plan | Partitions |
|---|---|---|---|
| `configs/datasets/sample_v1.json` | 20261217 | 3 types × 3 base scenarios × 1 variant × (nominal + 1 fault) = 18 runs | 34/33/33 %: one base scenario per partition and type |
| `configs/datasets/initial_v1.json` | 31415 | 3 types × 6 base scenarios × 2 variants × (nominal + 2 faults) = 108 runs | 60/20/20 %: 4/1/1 base scenarios per type |

Both recipes:

- use Latin hypercube sampling, F01 to F03 with the default severity ranges, no
  restoration runs, and the oracle `eval_v1` with each scenario's own requirements;
- embed `configs/controllers/v1_clean.json`, and a test checks that they agree with it.

The seeds are in the committed recipes. These datasets are therefore reproducible
benchmarks, not secret held-out sets; see [limitations.md](limitations.md).

## Sample dataset

`datasets/sample/` is the `sample_v1` store, committed to the repository: 18 runs,
2.3 MB on disk. It lets readers query a real store without running the simulator.

Tests:

- validate it in depth;
- check that it was generated from the committed recipe;
- regenerate it in a temporary directory and compare the dataset digest and run IDs.

Regenerate it only deliberately, after a change that alters simulated behaviour or the
run keys (for example a version bump):

```bash
rm -rf datasets/sample   # PowerShell: Remove-Item -Recurse datasets/sample
uv run autotrace-ai generate-dataset configs/datasets/sample_v1.json --store datasets/sample
```

Measured (`dataset-summary --store datasets/sample --validate --deep`):

- 18 completed runs, no simulation failures and no invalid runs.
- Verdicts: 13 pass and 5 fail.
- The 9 faulty runs are 3 each of F01, F02 and F03; each type has 1 fail.
- 2 of the 9 nominal runs fail.
- One collision, under F02.
- 2 cut-in draws were rejected.
- Deep validation: OK.

## Measured results: `initial_v1`

These are the measurements from
`uv run autotrace-ai generate-dataset configs/datasets/initial_v1.json`, followed by
`uv run autotrace-ai dataset-summary --validate --deep`. They were taken on
2026-12-17, on the Windows 10 development machine, with Python 3.11 and highway-env
1.12.2.

- Seed 31415, recipe hash `e9040c658ae2dcbb…`, dataset digest
  `353819b9bd05b8b8500de8c7cb94d28a848bed8b810aa8e351af74131f029bf3`.

**Plan**

- 108 planned runs, all 108 completed.
- 0 simulation failures, 0 invalid runs, 0 duplicates removed, 0 re-used.
- 18 base scenarios, 36 variants and 72 nominal/fault pairs.
- 1 rejected cut-in draw (Latin hypercube replacement).
- Deep validation: OK.

**Faults** (72 faulty runs)

| Fault | Runs | Severity drawn |
|---|---|---|
| F01 braking response delay | 24 | 0.4 to 1.4 s |
| F02 distance observation bias | 24 | −9.9 to +8.8 m |
| F03 relative velocity observation delay | 24 | 0.2 to 1.8 s |

**Verdicts and collisions**

| Group | Fail | Pass | Collisions |
|---|---|---|---|
| Nominal (36) | 7 | 29 | 2 |
| F01 (24) | 10 | 14 | 3 |
| F02 (24) | 8 | 16 | 5 |
| F03 (24) | 8 | 16 | 2 |
| **All (108)** | **33** | **75** | **12** |

| Scenario type | Nominal fail / runs | Faulty fail / runs | Collisions |
|---|---|---|---|
| Cut-in | 6 / 12 | 13 / 24 | 7 (2 nominal) |
| Emergency braking | 1 / 12 | 12 / 24 | 4 |
| Stop-and-go | 0 / 12 | 1 / 24 | 1 |

Failure modes: 17 time-to-collision violations, 12 collisions, 3 time-headway
violations and 1 distance violation.

Seven nominal runs fail, so some sampled scenarios are beyond what the
simulation-only controller handles without any fault: 6 of 12 nominal cut-in runs,
including 2 collisions, and 1 of 12 emergency-braking runs. This is a property of the
sampled parameter space, not of a fault. Such runs must not be counted as fault-caused
when a diagnosis is scored. The pairs make this possible: a fault can be credited only
where its nominal partner passes.

**Partitions** (base scenarios, runs)

| Partition | Base scenarios | Runs |
|---|---|---|
| Development | 12 | 72 |
| Validation | 3 | 18 |
| Held-out evaluation | 3 | 18 |

Each partition holds every scenario type equally often.

**Runtime**

- 58.5 s wall time for the whole call: planning, 108 runs, catalog commits and
  manifests.
- The per-run time covers simulation, oracle and writing files and public rows:
  - 46.7 s in total;
  - mean 0.43 s, median 0.44 s, max 1.07 s;
  - by scenario type: cut-in 0.36 s (20 s scenarios), emergency braking 0.38 s,
    stop-and-go 0.56 s (40 s scenarios).
- The end-to-end cost is 0.54 s per run.
- The dataset was generated twice into an empty store; the first time took 57.3 s,
  before duckdb and pyarrow were added to the recorded dependency versions. Both
  gave the same dataset digest, counts and verdicts.

**Storage**

| Part | Size |
|---|---|
| Public half (catalog 0.4 MB + telemetry 2.7 MB) | 2.94 MB |
| Ground-truth half (catalog 0.5 MB + telemetry tables 3.5 MB, signals 2.3 MB, traces 1.7 MB) | 7.54 MB |
| Run files per run | 89 kB |
| Everything, per run | 97 kB |

## Estimates for larger batches

These are linear extrapolations of the measurements above, for the same mix of scenario
types and the same machine, running one process. Each is an estimate, not a
measurement.

| Runs | Time (end to end, 0.54 s/run) | Storage (97 kB/run) |
|---|---|---|
| 1,000 | about 9 min | about 0.1 GB |
| 10,000 | about 1.5 h | about 1 GB |

The estimates rest on these assumptions:

- **Catalog cost.** Catalog transactions are assumed to stay cheap as the catalogs
  grow. This is not measured beyond 108 runs.
- **Scenario mix.** Stop-and-go runs take about 1.5 times as long as the others.
- **Batches.** Large batches should run in chunks with `--max-runs`. A plan above 500
  runs is refused without `--allow-large`, so that nobody starts thousands of
  simulations by accident.
- **No parallelism.** The generator does not run simulations in parallel.

Before a large batch, generate a small dataset with the same recipe settings and read
its `dataset-summary` estimate.
