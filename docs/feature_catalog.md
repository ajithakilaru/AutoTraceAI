# Feature catalog

Generated from `autotrace_ai.ml.features.FEATURES` by `uv run python -m autotrace_ai.ml.catalog`. Do not edit by hand. Design, leakage rules and measured findings: [features.md](features.md).

Pipeline version: `1.0.0`. Specification hashes with the default settings:

- restricted: `7502699cac1dc76c520b58eef5131c0cbe9bce3c1cfa2c9f9ce9c7116ee35136`
- assisted: `b8feab64533c40c83105cc2660d0ebb67d261ffc73e60aacfa6b250ccd487675`

Units: `1` marks counts and fractions. Every value is NaN where it is undefined; the last column says when.

## Restricted diagnostic features (33)

Computed from the public telemetry (measured ego motion, observation, command, controller status) and the public scenario script. Input of blind diagnosis. Stored in the public half of a store.

### Safety surrogate (observed)

| Feature | Unit | Outside simulation | Definition | Interpretation | NaN when |
|---|---|---|---|---|---|
| `obs_min_ttc_s` | s | yes: on-board log | Minimum of observed gap / closing speed over samples where the observed closing speed exceeds the oracle's minimum closing speed; 0 at an observed gap of 0. | How close to a collision the controller believed it was. Differs from the true minimum TTC when the observation is wrong. | the ego never closed on an observed lead |
| `obs_min_distance_m` | m | yes: on-board log | Minimum observed gap to the lead. | Smallest perceived clearance. | the sensor never reported a lead |
| `obs_min_time_headway_s` | s | yes: on-board log | Minimum of observed gap / measured ego speed while the ego drives at least the oracle's headway minimum speed. | Tightest perceived following time. | no lead was observed while the ego was moving |
| `obs_critical_ttc_duration_s` | s | yes: on-board log | Total time with an observed time-to-collision below the oracle's critical TTC (each sample counts until the next). | Exposure to perceived critical situations. | never |

### Ego kinematics

| Feature | Unit | Outside simulation | Definition | Interpretation | NaN when |
|---|---|---|---|---|---|
| `ego_speed_mean_mps` | m/s | yes: on-board log | Mean measured ego speed over the run. | Overall pace of the run. | never |
| `ego_speed_std_mps` | m/s | yes: on-board log | Standard deviation of the measured ego speed. | Speed variation: large in stop-and-go and in hard braking. | never |
| `ego_speed_drop_mps` | m/s | yes: on-board log | Largest drop of the measured speed below its running maximum. | Deepest slowdown of the run. | never |
| `ego_max_deceleration_mps2` | m/s² | yes: on-board log | Largest measured deceleration, as a magnitude (0 if the ego never braked). | Hardest braking. | never |
| `jerk_rms_mps3` | m/s³ | yes: on-board log | Root mean square of the measured jerk, with the oracle's jerk definition. | Overall harshness of the longitudinal control. | the run has fewer than 3 samples |
| `jerk_max_abs_mps3` | m/s³ | yes: on-board log | Largest magnitude of the measured jerk. | Single harshest change of acceleration (AEB onset, brake release). | the run has fewer than 3 samples |
| `jerk_p95_abs_mps3` | m/s³ | yes: on-board log | 95th percentile of the jerk magnitude. | Harshness without the single largest spike. | the run has fewer than 3 samples |

### Observation consistency

| Feature | Unit | Outside simulation | Definition | Interpretation | NaN when |
|---|---|---|---|---|---|
| `distance_rate_residual_rms_mps` | m/s | yes: on-board log | RMS of r_k = (d_k - d_{k-1}) / (t_k - t_{k-1}) - (v_k + v_{k-1}) / 2 over steps with a lead at both samples: the observed gap should change at the observed relative speed. | Disagreement between the two observed lead signals. Near 0.1 m/s in nominal runs; larger when one of them is delayed or jumps. A new lead (cut-in) also causes one large step. | fewer than two consecutive samples with a lead |
| `distance_rate_residual_max_abs_mps` | m/s | yes: on-board log | Largest \|r_k\|. | A single jump of the observed gap (bias onset, lead change) gives a large value. | fewer than two consecutive samples with a lead |
| `distance_rate_residual_median_abs_mps` | m/s | yes: on-board log | Median \|r_k\|. | Sustained disagreement, insensitive to single jumps: a delayed relative speed raises it, a constant distance bias does not. | fewer than two consecutive samples with a lead |
| `relative_speed_lag_s` | s | yes: on-board log | Lag L in [0, max_lag_s] minimising the median \|(v_k + v_{k-1}) / 2 - rate_{k-L}\|, where rate is the observed gap's rate of change. | Estimated delay of the observed relative speed behind the observed gap. About 0 in nominal runs. | too few lead samples, or the gap rate hardly varies |
| `lead_detected_fraction` | 1 | yes: on-board log | Fraction of samples with a detected lead. | How much of the run had a vehicle ahead in the ego's lane. | never |
| `lead_dropout_count` | 1 | yes: on-board log | Number of transitions from a detected lead to none. | Lead losses: lane changes of the lead, or a lead leaving the sensor range. | never |
| `estimated_lead_acceleration_max_abs_mps2` | m/s² | yes: on-board log | Largest magnitude of the controller's own lead acceleration estimate. | Spikes when the observed lead signals jump; real leads brake at most 9 m/s². | no status reported, or no lead |

### Actuation

| Feature | Unit | Outside simulation | Definition | Interpretation | NaN when |
|---|---|---|---|---|---|
| `command_residual_rms_mps2` | m/s² | yes: on-board log | RMS of e_k = a_k - u_{k-1} (measured acceleration minus the previous command) over steps where the ego moves at both samples. | How well the vehicle follows its commands. Limits and an actuation delay raise it. | the ego never moved for two consecutive samples |
| `command_residual_max_abs_mps2` | m/s² | yes: on-board log | Largest \|e_k\| over the same steps. | Worst single mismatch between command and response. | the ego never moved for two consecutive samples |
| `brake_command_residual_rms_mps2` | m/s² | yes: on-board log | RMS of e_k over moving steps whose previous command is a braking command (u_{k-1} <= -brake_threshold). | Response to braking commands only: a delayed brake leaves the vehicle coasting. | no braking command while moving |
| `brake_response_delay_s` | s | yes: on-board log | Longest time from a braking-command onset (moving, command crosses -brake_threshold) to the first later sample with measured acceleration <= -brake_threshold. A response cut off by the end of the run counts up to the end. | Command-to-deceleration latency: one control period in nominal runs, longer with a delayed brake. | no braking-command onset while moving |
| `brake_response_censored_count` | 1 | yes: on-board log | Number of braking-command onsets with no response before the run ended. | Usually 0; 1 when the run ended (often in a collision) before the brake acted. | never |

### Controller behaviour

| Feature | Unit | Outside simulation | Definition | Interpretation | NaN when |
|---|---|---|---|---|---|
| `state_transition_count` | 1 | yes: on-board log | Number of controller state changes. | How often the controller switched mode; chatter shows as many transitions. | the controller reports no status |
| `aeb_activation_count` | 1 | yes: on-board log | Number of times emergency braking became active. | Repeated AEB activations suggest oscillating perceived risk. | the controller reports no status |
| `aeb_active_duration_s` | s | yes: on-board log | Total time with emergency braking active (each sample counts until the next). | Length of emergency interventions. | the controller reports no status |
| `following_fraction` | 1 | yes: on-board log | Fraction of samples in the following state. | Share of the run spent following a lead. | the controller reports no status |
| `standstill_duration_s` | s | yes: on-board log | Total time in the stopped state. | Time held at a standstill. | the controller reports no status |

### Event-aligned

| Feature | Unit | Outside simulation | Definition | Interpretation | NaN when |
|---|---|---|---|---|---|
| `event_brake_command_onset_s` | s | proving ground only: needs scripted event times | Time from the anchor event to the first command <= -brake_threshold at or after it, within the window. | Controller reaction time to the scenario's key event. | no anchor event, or no braking command in the window |
| `event_deceleration_onset_s` | s | proving ground only: needs scripted event times | Time from the anchor event to the first measured acceleration <= -brake_threshold at or after it, within the window. | Vehicle reaction time to the key event: command onset plus actuation latency. | no anchor event, or no braking in the window |
| `event_min_obs_ttc_s` | s | proving ground only: needs scripted event times | obs_min_ttc_s restricted to the event window. | Perceived criticality of the key event itself. | no anchor event, or no closing lead in the window |
| `event_speed_drop_mps` | m/s | proving ground only: needs scripted event times | Measured speed at the anchor minus the lowest measured speed after it, within the window. | How much speed the ego shed in answer to the event. | no anchor event, or no sample at the anchor |
| `event_max_deceleration_mps2` | m/s² | proving ground only: needs scripted event times | Largest measured deceleration after the anchor, within the window. | Braking effort in answer to the event. | no anchor event, or no sample after it |

## Simulator-assisted features (12)

Computed with the simulator's true kinematics. An upper-bound reference only, never a diagnostic input. Stored in the ground-truth half of a store.

### Safety (true)

| Feature | Unit | Outside simulation | Definition | Interpretation | NaN when |
|---|---|---|---|---|---|
| `true_min_ttc_s` | s | no: simulation only | The oracle's minimum time-to-collision, from true kinematics. | Actual closeness to a collision; equals the stored safety metric. | the ego never closed on a vehicle in its path |
| `true_min_clearance_m` | m | no: simulation only | The oracle's minimum bumper-to-bumper clearance to the target. | Actual smallest gap; negative or 0 in a collision. | no vehicle was ever in the ego's path |
| `true_min_time_headway_s` | s | no: simulation only | The oracle's minimum time headway. | Actual tightest following time. | no vehicle in the path while the ego was moving |
| `true_critical_ttc_duration_s` | s | no: simulation only | The oracle's time below the critical TTC. | Actual exposure to critical situations. | never |

### Observation error (true)

| Feature | Unit | Outside simulation | Definition | Interpretation | NaN when |
|---|---|---|---|---|---|
| `distance_observation_residual_mean_m` | m | no: simulation only | Mean of observed gap minus true clearance, over samples with both an observed lead and a true target. | Systematic distance error of the sensor. Close to an injected distance bias: an upper-bound reference, not a diagnostic input. | no sample with both a lead and a target |
| `distance_observation_residual_std_m` | m | no: simulation only | Standard deviation of the same residual. | Changing distance error: activation of a bias, lead and target disagreeing during lane changes. | no sample with both a lead and a target |
| `distance_observation_residual_max_abs_m` | m | no: simulation only | Largest magnitude of the same residual. | Worst distance error. | no sample with both a lead and a target |
| `relative_velocity_residual_rms_mps` | m/s | no: simulation only | RMS of observed minus true relative velocity, over samples with both. | Relative-speed error; a delayed reading raises it whenever the speed changes. | no sample with both a lead and a target |
| `relative_velocity_residual_max_abs_mps` | m/s | no: simulation only | Largest magnitude of the same residual. | Worst relative-speed error. | no sample with both a lead and a target |

### Actuation (true)

| Feature | Unit | Outside simulation | Definition | Interpretation | NaN when |
|---|---|---|---|---|---|
| `true_brake_response_time_s` | s | no: simulation only | The oracle's longest brake response time: from a true braking stimulus (target braking, or a new closing target) to the ego's deceleration; a lower bound if the run ended first. | Whole-chain reaction time: perception, decision and actuation. | no braking stimulus |

### Scenario severity (true)

| Feature | Unit | Outside simulation | Definition | Interpretation | NaN when |
|---|---|---|---|---|---|
| `target_max_deceleration_mps2` | m/s² | no: simulation only | Largest true deceleration of the ego's target, as a magnitude. | How hard the vehicle ahead braked: a physical input of the scenario. | no vehicle was ever in the ego's path |
| `true_max_closing_speed_mps` | m/s | no: simulation only | Largest true closing speed (ego speed minus target speed). | How fast the ego approached its target at worst. | no vehicle was ever in the ego's path |
