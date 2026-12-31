# ACC and AEB controller

AutoTrace tests a simplified adaptive cruise control (ACC) with an autonomous emergency
braking (AEB) supervisor: `autotrace_ai.control.controller.AccAebController`. It is the
system under test whose failures later phases inject, detect, diagnose and minimise.

> **Simulation only.** The controller was developed independently for this project from
> textbook control laws. It is a research test subject, not production driving software.
> It has had no safety engineering applied and makes no claim to satisfy ISO 26262,
> ISO 15622, ISO 22839, UN R152 or any other standard. Its thresholds were chosen for
> simulation experiments, as described below.

## What the controller sees

The controller receives one `VehicleObservation` per control step and nothing else:

| Input | Symbol | Field |
|---|---|---|
| Ego speed | `v` | `ego_speed_mps` |
| Lead detected | | `lead_detected` |
| Gap to the lead, bumper to bumper | `d` | `lead_distance_m` |
| Lead speed minus ego speed | `dv` | `lead_relative_speed_mps` |

It does not read true simulator state, the scenario's scripted events or any future
information. The package `autotrace_ai.control` is on the blind side of the boundary,
and `tests/integration/test_boundary.py` fails if it imports ground truth. Ground truth is used
only to evaluate the controller afterwards, as in the plots and integration tests below.

From its own history the controller derives one more input: the lead's acceleration,
estimated from two consecutive observations (see [Lead acceleration estimate](#lead-acceleration-estimate)).

## Structure

```mermaid
flowchart LR
    obs[VehicleObservation] --> lead[Lead inputs<br/>plausibility check]
    lead --> acc[ACC law]
    lead --> est[Lead acceleration<br/>estimate]
    est --> aeb[AEB supervisor]
    lead --> aeb
    acc --> sm[State machine<br/>and arbitration]
    aeb --> sm
    sm --> lim[Jerk limit<br/>except AEB]
    lim --> cmd[ControllerAction]
    sm --> status[ControllerStatus<br/>to telemetry]
```

| Module | Content |
|---|---|
| `control.lead` | Lead inputs, plausibility clamp, lead acceleration estimator |
| `control.acc` | ACC law |
| `control.aeb` | Collision risk and AEB trigger and release conditions |
| `control.limits` | Jerk limit and command clipping |
| `control.controller` | States, transitions, arbitration, recorded status |

## Adaptive cruise control

```
a_cruise  = k_v * (v_set - v)
d_desired = d_0 + h * v
a_follow  = k_d * (d - d_desired) + k_dv * dv          (only with a detected lead)
a_acc     = clip(min(a_cruise, a_follow), -b_acc, a_max)
```

The cruise term tracks the set speed. The follow term is a constant-time-headway
spacing law: it steers the gap towards `d_0 + h * v` and damps the relative speed. The
smaller of the two wins, so a lead can only slow the ego down. The lead constrains
(state FOLLOWING) when `a_follow <= a_cruise`; a tie counts as following.

At the desired gap with zero relative speed, `a_follow = 0`; at set speed with no lead,
`a_cruise = 0`. Both are equilibria, which the integration tests check
(`test_following_settles_at_the_desired_gap`,
`test_free_driving_reaches_the_set_speed_without_overshoot`).

## Autonomous emergency braking

With closing speed `v_c = max(0, -dv)`, usable gap `d_use = d - d_margin`, lead speed
`v_lead = v + dv` and estimated lead deceleration `b_lead`:

```
ttc     = d / v_c
a_const = v_c^2 / (2 * d_use)                               lead keeps its speed
a_stop  = v^2 / (2 * (d_use + v_lead^2 / (2 * b_lead)))     lead brakes to a stop (b_lead > 0)
a_need  = max(a_const, a_stop)                               infinite when d_use <= 0
```

`a_const` is exact for a lead at constant speed and `a_stop` for a lead that stops
before the ego does. Taking the larger errs on the side of braking.

**Trigger.** AEB starts braking when, at one control step, all of these hold:

- AEB is enabled and a lead is detected;
- the ego is moving, `v > v_standstill`;
- the lead closes faster than the minimum, `v_c > v_c_min`;
- `ttc <= ttc_aeb` **or** `a_need >= a_trigger`.

**Command.** While active, AEB commands `-b_aeb`, overriding the ACC.

**Release.** AEB stays active until the lead is lost, the gap stops closing
(`v_c <= 0`) or the ego stops (then STOPPED). The release condition is weaker than the
trigger condition, which gives hysteresis: AEB does not toggle while the risk is
borderline (`test_aeb_holds_until_the_gap_stops_closing_then_releases_gradually`).

Why the lead deceleration matters: with `a_const` alone, the first version of v1_clean
triggered AEB 3.2 s after the lead began an 8 m/s² stop, and the true gap fell to
0.54 m. Raising the TTC threshold instead caused AEB activations in ordinary
stop-and-go traffic. With `a_stop`, AEB triggers 1.0 s after the lead starts braking
and the ego stops 32.6 m behind it. This is the reason for the estimator, recorded here
because it was a tuning decision made from simulation results.

## Lead acceleration estimate

```
v_lead_k = v_k + dv_k
a_lead_k = (v_lead_k - v_lead_{k-1}) / T
```

The estimate is 0 at the first observation of a lead and whenever the gap changes by
more than 1 m from what the two relative speeds predict
(`d_k - (d_{k-1} + (dv_{k-1} + dv_k) / 2 * T)`), which indicates a different vehicle,
for example after a cut-in. Only braking (`a_lead < 0`) is used.

The estimate is a plain difference with no filter. It passes perception errors straight
to the AEB: a delayed or noisy relative speed produces a wrong lead deceleration. That
sensitivity is deliberate: it is a realistic weak point for the fault-injection phase to
exercise.

## Plausibility check

Vehicles in these scenarios never drive backwards. A relative speed below `-v`, which
would imply a reversing lead, is clamped to `-v`, a stationary lead
(`test_a_reversing_lead_is_treated_as_stationary`). Malformed observations (NaN,
infinity, negative gaps or speeds, a detected lead without values or values without a
lead) are rejected by the `VehicleObservation` schema before they reach the controller.

## States and transitions

```mermaid
stateDiagram-v2
    [*] --> FREE_DRIVING: reset
    FREE_DRIVING --> FOLLOWING: a_follow <= a_cruise
    FOLLOWING --> FREE_DRIVING: lead lost or a_follow > a_cruise
    FREE_DRIVING --> EMERGENCY_BRAKING: AEB trigger
    FOLLOWING --> EMERGENCY_BRAKING: AEB trigger
    EMERGENCY_BRAKING --> STOPPED: v <= v_standstill
    EMERGENCY_BRAKING --> FOLLOWING: release, lead constrains
    EMERGENCY_BRAKING --> FREE_DRIVING: release, lead does not constrain
    FREE_DRIVING --> STOPPED: v <= v_standstill and a_acc <= 0
    FOLLOWING --> STOPPED: v <= v_standstill and a_acc <= 0
    STOPPED --> FOLLOWING: drive-off, lead constrains
    STOPPED --> FREE_DRIVING: drive-off, no lead
```

The rules are evaluated once per control step, in this order:

1. **EMERGENCY_BRAKING** if the AEB triggers, or if it is already active and has not
   released. From EMERGENCY_BRAKING the ego goes to STOPPED once `v <= v_standstill`.
2. **STOPPED** if `v <= v_standstill` and `a_acc <= 0`. The ego stays stopped until
   **drive-off**: `a_acc >= a_drive_off` **and** the path is clear, meaning no lead is
   detected or the lead moves away (`dv > 0`). Without the second condition the ego
   would creep up to a stopped vehicle after an emergency stop.
3. **FOLLOWING** if a detected lead constrains the ACC, otherwise **FREE_DRIVING**.

AEB is never triggered at standstill (`test_a_stopped_ego_does_not_trigger_aeb`).

**Reset.** `reset(config, control_period_s)` sets FREE_DRIVING, a previous command of
0 m/s², an empty lead estimate and no status. A run therefore starts with no memory of
an earlier one (`test_reset_clears_the_previous_run`). The first command is
jerk-limited from 0.

## Arbitration and limits

| State | Requested acceleration |
|---|---|
| EMERGENCY_BRAKING | `-b_aeb` |
| STOPPED | `-b_hold` |
| FOLLOWING, FREE_DRIVING | `a_acc` |

The request is then limited:

```
a_k = clip(a_requested, a_{k-1} - j_max * T, a_{k-1} + j_max * T)    except in EMERGENCY_BRAKING
a_k = clip(a_k, -b_aeb, a_max)
```

**Emergency braking exception.** While AEB is active the jerk limit is **not** applied:
the full AEB deceleration is commanded in the first control step. Reaching −8 m/s² at
2.5 m/s³ would take 3.2 s, longer than the time to collision the AEB reacts to. When
AEB releases, the jerk limit applies again, so the brake is reduced gradually from the
AEB level. After an emergency stop this means the brake command ramps from −8 to the
hold value of −1 m/s² over 2.8 s while the ego is already stationary; that is visible in
the emergency braking plot below.

The ACC alone never brakes harder than `b_acc` (3.5 m/s²). Only the AEB may command
more.

## Parameters: v1_clean

`configs/controllers/v1_clean.json` is the nominal tuning; every example scenario embeds
it under `controller.parameters`, and a test checks that they are identical. The set
speed `v_set` is a scenario setting (`controller.desired_speed_mps`), not part of the
tuning. All values are simulation-only choices.

| Symbol | Field | v1_clean | Reason |
|---|---|---|---|
| `h` | `time_headway_s` | 1.8 s | Within the range of usual ACC headway settings; at 30 m/s it asks for 58 m. |
| `d_0` | `standstill_distance_m` | 4.0 m | Room to stop behind a stationary vehicle. |
| `k_v` | `speed_gain_per_s` | 0.4 /s | Without a lead, the speed error decays with a 2.5 s time constant until the acceleration limit or the jerk limit binds. |
| `k_d` | `gap_gain_per_s2` | 0.25 /s² | Chosen with `k_dv` for a smooth gap response in the example runs. |
| `k_dv` | `relative_speed_gain_per_s` | 0.6 /s | Damps the gap response; in the stop-and-go run the true gap stays within 0.56 m of `d_desired` from 3 s on (it starts 2 m short). |
| `a_max` | `max_acceleration_mps2` | 2.0 m/s² | Comfortable acceleration. |
| `b_acc` | `max_deceleration_mps2` | 3.5 m/s² | Comfort braking limit of the ACC, of the order often quoted for ACC systems; harder braking is left to the AEB. |
| `j_max` | `max_jerk_mps3` | 2.5 m/s³ | Comfort jerk limit; 0.25 m/s² per 0.1 s control step. |
| `v_standstill` | `standstill_speed_mps` | 0.1 m/s | Below this the ego counts as stopped. |
| `b_hold` | `standstill_hold_deceleration_mps2` | 1.0 m/s² | Holds the stopped ego. |
| `a_drive_off` | `drive_off_acceleration_mps2` | 0.3 m/s² | Smallest ACC request that ends a standstill, so noise does not start the ego. |
| | `aeb_enabled` | true | AEB can be disabled to study the ACC alone. |
| `ttc_aeb` | `aeb_ttc_threshold_s` | 1.5 s | Last-resort trigger when the deceleration criterion misjudges, for example a vehicle that appears close. |
| `a_trigger` | `aeb_trigger_deceleration_mps2` | 5.0 m/s² | Above the ACC limit with a margin: AEB acts only when the ACC's authority is clearly insufficient. |
| `b_aeb` | `aeb_deceleration_mps2` | 8.0 m/s² | Full braking, below the ego's 9 m/s² limit. |
| `v_c_min` | `aeb_min_closing_speed_mps` | 0.5 m/s | Ignores near-zero closing speeds, where TTC is meaningless. |
| `d_margin` | `aeb_distance_margin_m` | 2.0 m | Gap the AEB aims to keep; equals the 2 m minimum-distance requirement of the emergency braking scenario. |

Validation rules: `b_aeb >= b_acc`, `b_hold <= b_acc`, and in a scenario `a_max`, `b_aeb`
and `v_set` must not exceed the ego vehicle's limits. A different tuning can be tried
without editing scenarios:
`uv run autotrace-ai simulate configs/scenarios/cut_in.json --controller-parameters my_tuning.json`.

## Recorded telemetry

Every `TelemetrySample` carries the final command in `action` and a `controller_status`:

| Field | Meaning |
|---|---|
| `action.acceleration_mps2` | **Final command**, after arbitration and limits. |
| `controller_status.state` | Active state after this step's transition. |
| `controller_status.acc_request_mps2` | ACC request `a_acc`, within the ACC limits. |
| `controller_status.requested_acceleration_mps2` | **Requested acceleration** after arbitration, before the jerk limit. |
| `controller_status.aeb_active` | **Braking activation**: whether AEB commands braking at this step. |
| `controller_status.perceived_ttc_s` | TTC computed from the observation, or null. |
| `controller_status.estimated_lead_acceleration_mps2` | Lead acceleration estimate, or null. |

All of it is computed from the observation, so it is public data. The interface method
`DrivingController.status()` provides it; controllers without state return `None`.

## Assumptions and limits

- **Longitudinal only.** The controller never steers; the ego keeps its lane.
- **One lead.** It reacts only to the nearest vehicle ahead in its lane, as reported by
  the sensor. It does not anticipate a cut-in before the vehicle's centre crosses the
  lane line, because the ideal sensor does not report it before then.
- **Constant set speed** for the whole run; no driver inputs, overrides or warnings.
- **No actuator model in the controller.** It assumes the command is applied; the
  backend applies it in the next physics step.
- **Unfiltered estimate.** The lead acceleration estimate has no filter (see above).
- **Thresholds chosen in simulation.** v1_clean was tuned on the three example
  scenarios with the ideal sensor. Other scenarios, sensors or simulators may need other
  values. Nothing here shows the controller is safe in general.

## Results with v1_clean

Recorded on 2026-12-17 (Windows 10, highway-env 1.12.2, seed 42, physics 20 Hz,
control 10 Hz, ideal sensor, no fault). Gaps are true bumper-to-bumper gaps read from
the ground-truth trace, not from the controller. These numbers describe this
simulation-only controller in this simulator and nothing else.

| Scenario | Outcome | AEB | States | Smallest true gap | Command range |
|---|---|---|---|---|---|
| emergency_braking | completed, ego stopped | 6.0 s to 9.5 s | following, emergency_braking, stopped | 32.61 m at 9.6 s | −8.00 to 0.10 m/s² |
| cut_in | completed | not activated | free_driving, following | 20.05 m at 7.1 s | −3.50 to 0.35 m/s² |
| stop_and_go | completed | not activated | following | 4.96 m at 25.3 s | −2.21 to 1.44 m/s² |
| emergency_braking, AEB disabled | collision at 9.80 s | disabled | following | 0 m | −3.50 to 0.10 m/s² |

The last row shows why the AEB exists: the ACC alone, limited to 3.5 m/s², cannot stop
for a lead that brakes at 8 m/s². The trace digests of the three nominal runs are in
`tests/golden/simulation_runs.json`.

### Telemetry plots

Speed and gap are true values from the trace; requests and state come from the
recorded telemetry. Grey shading marks AEB activity.

![Emergency braking](images/controllers/emergency_braking.png)

![Cut-in](images/controllers/cut_in.png)

![Stop-and-go](images/controllers/stop_and_go.png)

### Reproducing the results

```bash
uv run autotrace-ai simulate configs/scenarios/emergency_braking.json --plot docs/images/controllers/emergency_braking.png
uv run autotrace-ai simulate configs/scenarios/cut_in.json --plot docs/images/controllers/cut_in.png
uv run autotrace-ai simulate configs/scenarios/stop_and_go.json --plot docs/images/controllers/stop_and_go.png
uv run pytest tests/unit/test_control.py tests/integration/test_control_scenarios.py
```

The AEB-disabled row is produced by
`test_without_aeb_the_acc_alone_collides_in_emergency_braking`, or by
`--controller-parameters` with a copy of v1_clean whose `aeb_enabled` is `false`.
