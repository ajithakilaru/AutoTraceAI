# Telemetry and deterministic safety evaluation

This document defines what a run records, how the safety oracle measures it, and how a
run is judged PASS, FAIL or INVALID. Everything here is plain arithmetic over recorded
true kinematics. No machine learning, no language model and no random number takes
part, and the oracle never reads a fault label.

All thresholds below are **project-specific research assumptions**. They were chosen
to make failures in this simulator visible and comparable. They are not taken from a
standard, are not validated for any vehicle, and must not be read as acceptance
criteria for real driving software. The controllers judged here are simulation-only.

Code: `autotrace_ai.telemetry` (recording, metadata, plots), `autotrace_ai.safety`
(geometry, series, metrics, requirements, evaluator, signature, report) and the private
models in `autotrace_ai.ground_truth.telemetry` and `autotrace_ai.ground_truth.evaluation`.

## Telemetry recording

`build_telemetry(scenario, result, trace, signals)` turns one run into a private
`TelemetryTable`: one `TelemetryRow` per control step.

- **Sampling frequency.** Signals are sampled at the control rate, `1 / control_period_s`.
  That is 10 Hz in every sample scenario. The physics rate (`time_step_s`, 20 Hz in the
  samples) is recorded in the table but not sampled.
- **Shorter last interval.** A collision ends the run at the physics step where it is
  detected. The last interval of a collision run can therefore be shorter by whole
  physics steps; in the samples it is 0.05 s. No other irregular interval is accepted.
- **Consistency.** Before a table is built, the public result, the true-state trace and the
  signal trace are cross-checked for the same run id, scenario hash, length, times and
  sampling period. They must also agree on the collision flag and termination reason,
  and every actor id must be known. Any disagreement raises
  `TelemetryConsistencyError`. `evaluate_run` turns that into an INVALID verdict.
- **Metadata.** `telemetry.metadata.experiment_metadata` records the seed, the
  configuration and scenario hashes, and the versions of Python, gymnasium,
  highway-env, matplotlib, numpy and pydantic.

| Requested signal | Fields of `TelemetryRow` |
|---|---|
| Timestamp | `step_index`, `time_s` |
| Ego and target positions | `ego_position_m`, `ego_lateral_position_m`, `ego_lane_index`, `ego_heading_rad`, `target_id`, `target_position_m`, `target_lateral_position_m` |
| Ego and target velocities | `ego_speed_mps`, `target_speed_mps` (plus `target_acceleration_mps2`) |
| True and observed relative distance | `true_distance_m` (bumper to bumper, oracle geometry), `ideal_distance_m` (fault-free sensor), `observed_distance_m` (what the controller saw) |
| True and observed relative velocity | `true_relative_velocity_mps`, `ideal_relative_velocity_mps`, `observed_relative_velocity_mps` |
| Requested and actual acceleration | `requested_acceleration_mps2` (controller), `applied_acceleration_mps2` (after the fault layer), `ego_acceleration_mps2` (measured from true speed) |
| Controller state | `controller_state` |
| AEB activation | `aeb_active` |
| Collision events | `collision`, `collision_actor_id` |
| Scenario events | `events_started` (labels `actor:event_type`, at the first sample at or after the event start) |

Units, definitions, the visibility tier and when each field is null are listed in the
[data dictionary](data_dictionary.md#telemetry-signals). The table is ground truth: it
holds true distances and speeds, so it never reaches blind diagnosis (ADR-028).

The **target** comes from true geometry: the nearest vehicle ahead in the ego's path.
The **lead** is whatever the controller's lane-based sensor reports. The two usually
agree. They can differ during a cut-in, when a vehicle overlaps the ego's path before
its centre crosses into the ego lane.

## Geometry

Defined in `autotrace_ai.safety.geometry`. The road is straight; `x` is along it and `y`
across it.

- **Footprint.** Each vehicle is a rectangle of length `L` and width `W`, rotated by its
  heading `h`. The oracle uses the axis-aligned bounding box of that rectangle:
  - half extent along the road `(L |cos h| + W |sin h|) / 2`;
  - half extent across it `(L |sin h| + W |cos h|) / 2`.

  For `h = 0` this is the rectangle itself. While a vehicle changes lanes (up to
  0.12 rad in the samples) the box is slightly larger, which errs on the safe side.
- **In path.** A vehicle is in the ego's path when its box overlaps the ego's box across
  the road, by more than `lateral_overlap_margin_m` (0 m in `eval_v1`). Overlap must be
  strict: boxes that only touch are not in path.
- **Target.** Among the vehicles in path whose centre is ahead of the ego's centre, the
  target is the one with the smallest clearance. On a tie, the smaller actor id wins.
- **Clearance (bumper to bumper).**
  `d = (x_target − half_along_target) − (x_ego + half_along_ego)`. It is signed: a
  negative value means the boxes overlap along the road.

  Centre-to-centre distance would overstate the gap by half of both lengths: 5 m for two
  5 m cars, more for a truck. The safety metrics therefore never use it.
- **Collision partner.** When the simulator reports an ego collision, the partner is the
  actor whose box is closest to the ego's box.

## Metrics

All metrics use samples `k = 0 .. n−1` at times `t_k`. `v` is speed, `a` is actual
acceleration, `d_k` is clearance to the target and `c_k = v_ego,k − v_target,k` is the
closing speed.

| Metric | Definition | Unit |
|---|---|---|
| Collision occurrence | Whether the run ended in an ego collision; its time and partner. | yes/no, s |
| Minimum vehicle clearance | `min d_k` over samples with a target. | m |
| Minimum valid TTC | `min TTC_k` over samples where TTC is defined (below). | s |
| Minimum time headway | `min THW_k`, with `THW_k = max(d_k, 0) / v_ego,k` if a target exists and `v_ego,k ≥ headway_min_speed_mps`. | s |
| Brake response time | Largest time from a braking stimulus to the ego's response (below). | s |
| Maximum deceleration | `max(0, −a_k)`, largest over the run. | m/s² |
| Maximum longitudinal jerk | Largest `|j_k|`, with `j_k = (a_k − a_{k−1}) / ((t_k − t_{k−2}) / 2)` for `k ≥ 2`. | m/s³ |
| Time below critical TTC | `Σ (t_{k+1} − t_k)` over `k < n−1` with a defined `TTC_k < critical_ttc_s`. | s |
| First safety violation timestamp | Earliest violation time over all requirements. | s |

Each metric reports a value, the time at which the extreme occurred, the actor involved
and a status. The status is one of:

- `valid`;
- `lower_bound`: the true value is at least this large;
- `not_applicable`: the situation never arose, on complete data;
- `invalid`.

### TTC handling

`TTC_k = d_k / c_k` under a constant-speed assumption. The cases:

| Situation | TTC |
|---|---|
| Target in path, `d_k > 0`, closing faster than `ttc_min_closing_speed_mps` (0.1 m/s) | `d_k / c_k` |
| Clearance zero or negative (touching or overlapping) | `0` |
| Target not closing: the same speed, pulling away, or closing slower than 0.1 m/s | undefined |
| Ego and target both stationary | undefined (closing speed 0) |
| Stationary target, moving ego | `d_k / v_ego,k`: an ordinary closing case |
| Vehicle beside the ego, in an adjacent lane, or changing lanes without overlapping the ego's path yet | undefined: it is not the target |
| No vehicle ahead in the path | undefined |

"Undefined" is not "infinite". Undefined samples are skipped by the minimum. If TTC is
undefined throughout a complete run, the metric is `not_applicable` and a minimum-TTC
requirement is satisfied, with a note saying so. A **lateral interaction** becomes
relevant from the first sample at which the other vehicle's box overlaps the ego's path.
This is why a cut-in can create a target, and a small TTC, before the vehicle's centre
reaches the ego lane. The 0.1 m/s floor keeps sensor-level rounding from producing
TTC values of thousands of seconds.

### Brake response time

A **stimulus** begins at sample `k` in either of two cases:

- the target starts braking at least `brake_stimulus_deceleration_mps2` (2.0 m/s²);
- a new target appears in the path while the ego is closing on it, as in a cut-in.

The **response** is the first sample at or after the stimulus at which the ego's actual
deceleration reaches `brake_response_deceleration_mps2` (0.5 m/s²). The metric is the
longest stimulus-to-response time in the run. If the run ends before the response,
the time up to the end is reported with status `lower_bound` (censored).

### Jerk

`a_k` is the mean acceleration over `(t_{k−1}, t_k]`. Two consecutive means are therefore
half an interval each from their shared sample, which gives the divisor. `a_0` is a
convention (0), not a measurement, so jerk needs at least three samples and starts at
`k = 2`. The jerk includes the AEB step and the arrival at standstill, so values of
45–80 m/s³ in emergency braking are expected (see limitations).

## Requirements, statuses and verdict

A `SafetyRequirement` names a metric and, for all but `no_collision`, a threshold. The
direction depends on the metric:

- **`min_*` metrics** (distance, TTC, time headway) are violated when the value is below
  the threshold.
- **`max_*` metrics** (brake response time, deceleration, jerk, time below critical
  TTC) are violated when the value is above it.

A value exactly at the threshold satisfies the requirement. Brake response time and
time below critical TTC are measured on the physics-step grid, so a difference of less
than 1e-9 s counts as equal. Without that tolerance, float rounding of the grid times
would create violations.

Each requirement gets one of three statuses:

| Metric status | Requirement status |
|---|---|
| `valid`, within the threshold | SATISFIED |
| `valid`, beyond the threshold | VIOLATED, with the first violation time and actor |
| `lower_bound` beyond the threshold | VIOLATED (the true value is at least as bad) |
| `lower_bound` within the threshold | UNDETERMINED |
| `not_applicable` | SATISFIED, with a note |
| `invalid` | UNDETERMINED |

The first violation time is when the requirement first stopped holding:

| Requirement | First violation time |
|---|---|
| `no_collision` | the collision time |
| A `min_*` requirement | the first sample below the threshold |
| A `max_*` requirement, except the two below | the first sample above the threshold |
| Brake response time | the stimulus time plus the threshold, the moment the allowed time ran out |
| Time below critical TTC | the moment the accumulated time passed the threshold |

The run verdict, in order:

1. **INVALID** if the run cannot be judged. No metric is reported in that case. The
   reasons are any of:
   - the simulation failed, or its records are inconsistent;
   - there are fewer than two samples;
   - a time is not finite;
   - a time step is zero, negative or irregular;
   - the sampling period is wrong;
   - the ego's speed or acceleration is missing;
   - target values are missing, or present without a target;
   - a collision occurs before the last sample.
2. **FAIL** if any requirement is VIOLATED.
3. **INVALID** if any requirement is UNDETERMINED, or there is no requirement at all.
4. **PASS** otherwise.

Missing or invalid data can therefore make a run INVALID, never PASS. An injected fault
plays no part: a faulty run that meets every requirement passes, and a nominal run that
violates one fails.

## Failure signature

A failed run yields a public `FailureSignature`, built by `safety.signature`:

- **Failure mode:** the most severe violated metric, in the `FailureMode` order:
  1. collision;
  2. distance;
  3. TTC;
  4. time headway;
  5. brake response;
  6. critical-TTC exposure;
  7. deceleration;
  8. jerk.
- **Violated requirements** and the **first violation time**.
- **Affected actor:** the actor involved in the most severe violation.
- **Event pattern:** a time-ordered list of up to 500 events, of these kinds:
  - scenario events;
  - controller state changes;
  - AEB activation and release;
  - requirement violations;
  - the collision.

The signature carries no true distance and no true speed, only times, ids and event
kinds. As noted in [limitations.md](limitations.md), the violation times are derived from
true kinematics.

## Thresholds (research assumptions)

Oracle settings, `configs/safety/eval_v1.json` (settings hash `abeb6d49f6495adb`):

| Setting | Value | Rationale |
|---|---|---|
| `lateral_overlap_margin_m` | 0.0 m | Only a real overlap of footprints counts as in path; widening it would make vehicles in adjacent lanes targets. |
| `ttc_min_closing_speed_mps` | 0.1 m/s | Below this, TTC is dominated by rounding and is not a meaningful conflict. |
| `critical_ttc_s` | 1.5 s | Common order of magnitude in the TTC literature for a critical encounter; chosen, not derived. |
| `headway_min_speed_mps` | 1.0 m/s | Headway diverges as speed goes to zero; below walking pace it says nothing. |
| `brake_stimulus_deceleration_mps2` | 2.0 m/s² | Clearly above the gentle speed adjustments of the scripted traffic, clearly below emergency braking. |
| `brake_response_deceleration_mps2` | 0.5 m/s² | Distinguishes deliberate braking from coasting and rounding. |

Requirement thresholds. The sample scenarios carry their own requirements:

| Scenario | Requirements |
|---|---|
| emergency braking | SR-001 no collision; SR-002 TTC ≥ 1.5 s; SR-003 clearance ≥ 2 m |
| cut-in (all three) | SR-001; SR-002; SR-004 time headway ≥ 0.6 s |
| stop-and-go | SR-001; SR-003 clearance ≥ 1 m |

The extended set `configs/safety/requirements_extended.json` (`extended_v1`) applies all
six requirements to every scenario:

| Id | Requirement | Threshold | Rationale |
|---|---|---|---|
| SR-001 | No collision | – | Any contact is a failure. |
| SR-002 | Minimum TTC | ≥ 1.5 s | Same as the critical TTC, and as the AEB's TTC trigger in v1_clean. |
| SR-003 | Minimum clearance | ≥ 2 m | Half the 4 m standstill gap of the v1_clean tuning; a smaller gap means the controller lost most of its margin. |
| SR-004 | Minimum time headway | ≥ 0.6 s | A third of the ACC's 1.8 s target headway, leaving room for the transient after a cut-in. |
| SR-005 | Maximum brake response time | ≤ 1.0 s | Generous for an automated system at a 0.1 s control period. |
| SR-006 | Maximum time below critical TTC | ≤ 0.5 s | A short excursion below 1.5 s is tolerated, a sustained one is not. |

These values reflect the developer's judgement for this simulator. Different thresholds
would change which runs pass.

## Measured results

Produced by `uv run python examples/safety_metrics_report.py` with autotrace-ai 0.1.0,
oracle settings `eval_v1` (hash `abeb6d49f6495adb`) and seed 42 in every scenario, on
Windows 10 with Python 3.11.16 and highway-env 1.12.2, on 2026-12-17. The fault
configurations are the files of the same name in `configs/faults/`.

Metrics and verdict under each scenario's own requirements:

| run | verdict | collision | min clearance | min TTC | min headway | max brake response | max deceleration | max \|jerk\| | time below critical TTC |
|---|---|---|---|---|---|---|---|---|---|
| emergency_braking | PASS | no | 32.61 m | 5.39 s | 1.83 s | 0.30 s | 8.00 m/s² | 65.73 m/s³ | 0.00 s |
| cut_in | PASS | no | 20.05 m | 7.44 s | 0.87 s | 0.60 s | 3.50 m/s² | 2.50 m/s³ | 0.00 s |
| stop_and_go | PASS | no | 4.96 m | 2.93 s | 2.00 s | 0.60 s | 2.21 m/s² | 2.24 m/s³ | 0.00 s |
| emergency_braking_traffic | PASS | no | 32.61 m | 5.39 s | 1.83 s | 0.30 s | 8.00 m/s² | 65.73 m/s³ | 0.00 s |
| cut_in_traffic | PASS | no | 20.05 m | 7.44 s | 0.87 s | 0.60 s | 3.50 m/s² | 2.50 m/s³ | 0.00 s |
| cut_in_close | FAIL | 6.05 s | 0.00 m | 0.00 s | 0.00 s | 0.40 s | 8.00 m/s² | 80.00 m/s³ | 0.75 s |
| emergency_braking + braking_response_delay | PASS | no | 19.08 m | 2.57 s | 1.72 s | 0.90 s | 8.00 m/s² | 63.45 m/s³ | 0.00 s |
| emergency_braking + braking_response_delay_severe | FAIL | 9.55 s | 0.00 m | 0.00 s | 0.00 s | 1.80 s | 8.00 m/s² | 61.68 m/s³ | 1.55 s |
| emergency_braking + braking_response_delay_late_onset | FAIL | 9.60 s | 0.00 m | 0.00 s | 0.00 s | 1.80 s | 8.00 m/s² | 63.38 m/s³ | 1.60 s |
| emergency_braking + distance_observation_bias | PASS | no | 23.49 m | 3.38 s | 1.72 s | 0.50 s | 8.00 m/s² | 72.50 m/s³ | 0.00 s |
| emergency_braking + relative_velocity_observation_delay | PASS | no | 21.55 m | 2.92 s | 1.75 s | 0.90 s | 8.00 m/s² | 65.02 m/s³ | 0.00 s |
| emergency_braking + relative_velocity_observation_delay_severe | FAIL | 9.40 s | 0.00 m | 0.00 s | 0.00 s | 1.00 s | 8.00 m/s² | 45.00 m/s³ | 1.40 s |
| cut_in + braking_response_delay | PASS | no | 18.25 m | 6.92 s | 0.79 s | 1.20 s | 3.50 m/s² | 5.00 m/s³ | 0.00 s |
| stop_and_go + distance_observation_bias | FAIL | 8.55 s | 0.00 m | 0.00 s | 0.00 s | 0.30 s | 2.35 m/s² | 2.50 m/s³ | 1.95 s |
| stop_and_go + distance_observation_bias_mild | FAIL | no | 0.96 m | 1.87 s | 1.75 s | 0.60 s | 2.28 m/s² | 2.24 m/s³ | 0.00 s |
| stop_and_go + distance_observation_bias_conservative | PASS | no | 12.96 m | 5.27 s | 2.00 s | 0.70 s | 2.06 m/s² | 2.50 m/s³ | 0.00 s |

Verdict under the extended requirement set `extended_v1`:

| run | verdict | first violation | failure mode | affected actor | violated |
|---|---|---|---|---|---|
| emergency_braking | PASS | – | – | – | – |
| cut_in | PASS | – | – | – | – |
| stop_and_go | PASS | – | – | – | – |
| emergency_braking_traffic | PASS | – | – | – | – |
| cut_in_traffic | PASS | – | – | – | – |
| cut_in_close | FAIL | 5.30 s | collision | cut_in_vehicle | SR-001, SR-002, SR-003, SR-004, SR-006 |
| emergency_braking + braking_response_delay | PASS | – | – | – | – |
| emergency_braking + braking_response_delay_severe | FAIL | 6.10 s | collision | lead | SR-001 to SR-006 |
| emergency_braking + braking_response_delay_late_onset | FAIL | 6.10 s | collision | lead | SR-001 to SR-006 |
| emergency_braking + distance_observation_bias | PASS | – | – | – | – |
| emergency_braking + relative_velocity_observation_delay | PASS | – | – | – | – |
| emergency_braking + relative_velocity_observation_delay_severe | FAIL | 8.00 s | collision | lead | SR-001, SR-002, SR-003, SR-004, SR-006 |
| cut_in + braking_response_delay | FAIL | 6.30 s | brake_response_violation | cut_in_vehicle | SR-005 |
| stop_and_go + distance_observation_bias | FAIL | 6.60 s | collision | lead | SR-001, SR-002, SR-003, SR-004, SR-006 |
| stop_and_go + distance_observation_bias_mild | FAIL | 9.90 s | distance_violation | lead | SR-003 |
| stop_and_go + distance_observation_bias_conservative | PASS | – | – | – | – |

Scenario hashes:

- `emergency_braking`: `ca79edaf5c32ff49cc4209ab51fa6923e74ed505de0365553a098f872838bffc`
- `cut_in`: `3f02876a935965d9ef3ead441d0fb3710e3bbd7a025229311cb983f07a2b361d`
- `stop_and_go`: `2ad1649d2a6b971cf16e2fd8a32fa5cbec7f1baee28e0dcb4556f98c07710d01`
- `emergency_braking_traffic`: `19ffeaecfe70737c9a852f8e57d224c63cf00da0f5227b40cbe532b8f2c311ff`
- `cut_in_traffic`: `29559507489d504b682dc8bab4d15af4936b50a5fe8c9c928bd2c2bb4fcde547`
- `cut_in_close`: `95ed1489cfe6f570b0d8d89be203e92d00e7c62ada9fc11dc9372c620f4c15f7`

Observations, as measured. They are not findings about a cause.

- **No-fault failure.** `cut_in_close` fails although no fault is injected.
  - The cut-in vehicle overlaps the ego's path at 5.30 s, 6.9 m ahead, while the ego
    closes at 10 m/s. TTC is already 0.69 s.
  - The ego's sensor reports the vehicle as lead only once its centre crosses into the
    lane. AEB engages at 5.60 s.
  - The collision follows at 6.05 s.

  This is a limit of the scenario and the controller, not of a fault.
- **Faulty runs can pass.**
  - F01 0.6 s, F02 +8 m and F03 0.8 s in emergency braking all pass.
  - The negative distance bias in stop-and-go enlarges the smallest clearance from
    4.96 m to 12.96 m.
- **The requirement set decides.** `cut_in + braking_response_delay` passes the scenario's
  requirements but fails SR-005, with a brake response of 1.20 s.
  `stop_and_go + distance_observation_bias_mild` fails only on clearance: 0.96 m, below
  the scenario's 1 m (and the extended 2 m), without a collision.
- **Background traffic is never the target.** The two traffic variants give the same
  metrics as their base scenarios: the background actors never enter the ego's path.

### Trace plots

`autotrace-ai evaluate <scenario> [--fault <fault>] --plot <png>` writes six panels:

1. speeds;
2. true clearance against the observed gap;
3. relative velocity;
4. TTC with the critical band;
5. requested and actual acceleration;
6. controller state.

Shading marks AEB activity and TTC below critical. A grey dashed line marks a scripted
event, a red dashed line a requirement's first violation and a dotted line the collision.

Nominal run, PASS (`uv run autotrace-ai evaluate configs/scenarios/emergency_braking.json --plot docs/images/safety/emergency_braking.png`):

![Emergency braking, nominal, PASS](images/safety/emergency_braking.png)

Failure without a fault, FAIL (`uv run autotrace-ai evaluate configs/scenarios/cut_in_close.json --plot docs/images/safety/cut_in_close.png`):

![Close cut-in, FAIL](images/safety/cut_in_close.png)

Failure with an injected fault, FAIL (`uv run autotrace-ai evaluate configs/scenarios/emergency_braking.json --fault configs/faults/braking_response_delay_severe.json --plot docs/images/safety/emergency_braking_F01_severe.png`):

![Emergency braking with severe braking response delay, FAIL](images/safety/emergency_braking_F01_severe.png)

## Tests

Every metric has an analytically verifiable test in `tests/unit/test_safety_metrics.py`,
`tests/unit/test_safety_geometry.py` and `tests/unit/test_safety_requirements.py`. These tests
build hand-written series, for example a constant closing speed, so that clearance, TTC
and exposure time follow by hand.

Further tests cover:

- **Invalid data** (`tests/integration/test_safety_validity.py`): missing values, short traces, zero
  and negative time steps, irregular sampling and invalid simulation results. Each
  makes the run INVALID or the requirement UNDETERMINED, never PASS.
- **Recording** (`tests/integration/test_telemetry_recording.py`).
- **Closed-loop runs** (`tests/integration/test_safety_integration.py`), checked against the values
  above.

## Limitations

See also [limitations.md](limitations.md#safety-evaluation).

- **Jerk artefacts.** The jerk includes the AEB step and the arrival at standstill, where
  HighwayEnv's speed floor ends braking within one step. The maximum jerk of emergency
  braking (65.73 m/s³ at 9.7 s) is that arrival, not a control action. No requirement
  on jerk is configured.
- **Target and sensor lead can differ.** The oracle's target is based on footprint
  overlap; the sensor's lead is based on the lane of the vehicle's centre. This is
  deliberate, so a sensor's simplification cannot hide a conflict. It does mean the
  oracle can see a conflict earlier than the controller can.
- **Axis-aligned boxes** overstate the footprint of a turning vehicle by up to
  `L |sin h|`, about 0.6 m at 0.12 rad: conservative.
- **Constant-speed TTC.** It ignores accelerations. A braking lead can give a large TTC
  shortly before a conflict. The brake-response and exposure metrics partly cover this.
- **Brake response is defined by two thresholds** (2.0 and 0.5 m/s²). Other definitions,
  such as response to the observed rather than the true stimulus, would give other
  values.
- **Time resolution** is the control period (0.1 s), with one shorter last interval in a
  collision run. Extremes between samples are not resolved.
- **The thresholds are research assumptions**, as listed above.
