# Data dictionary

This file is generated from the schema models by
`uv run python -m autotrace_ai.data_dictionary`. Do not edit it by hand; change the
models and regenerate. A test fails if the file is out of date.

## Conventions

### Units

All quantities are in SI units. The unit is part of the field name:

| Suffix | Unit | Quantity |
|---|---|---|
| `_s` | s | time, duration |
| `_m` | m | position, distance, length |
| `_mps` | m/s | speed |
| `_mps2` | m/s² | acceleration |
| `_mps3` | m/s³ | jerk (rate of change of acceleration) |
| `_rad` | rad | angle |
| `_per_s` | 1/s | controller gain |
| `_per_s2` | 1/s² | controller gain |

Because unknown fields are rejected, a file that uses another unit, for example
`initial_speed_kph`, fails validation instead of being misread. The value ranges in
the tables below also catch most unit mistakes: a speed of 108, meant as km/h, is
above the limit of 70 m/s. Two fields have no suffix because their unit depends on
the metric: `threshold` and `value`, whose unit is given by the neighbouring `unit` field.

### Frames and signs

- Positions are measured along the road, from its start to the centre of the vehicle.
- Lane 0 is the rightmost lane. Lane indices increase to the left.
- Distances between vehicles are bumper-to-bumper gaps.
- Relative speed is lead speed minus ego speed, so it is negative while the gap closes.
- Commanded and measured accelerations are signed: negative means braking.
- Limits named `max_deceleration_mps2` and the `acceleration_mps2` of a speed-change
  event are positive magnitudes.
- Steering angle and lateral position are positive to the left.

### General rules

- Models are immutable. Unknown fields, NaN and infinity are rejected.
- Times are simulation times, starting at 0 at the beginning of a run.
- `schema_version` is 1 for every model described here.
- Identifiers: actor identifiers match `^[a-z][a-z0-9_]{0,31}$` and `ego` is reserved;
  requirement identifiers match `^SR-[0-9]{3}$`; hashes are 64 lowercase hex characters.

### Visibility

| Tier | Package | Who may read it |
|---|---|---|
| Public | `autotrace_ai.schemas` | Every component, including blind diagnosis. |
| True state and signals | `autotrace_ai.ground_truth.reference` | Execution loop, safety oracle. |
| Fault labels | `autotrace_ai.ground_truth.faults` | Fault injection, offline scoring. |

`Intervention` is public: it names components, never a fault, so a blind
counterfactual may request one. `SignalSample` pairs the true and the perceived
observation, and the commanded and the applied command, so it is ground truth.

### Hashing

`ScenarioConfig.scenario_hash()` is the SHA-256 of the canonical JSON of the scenario
(sorted keys, compact separators), without `name` and `description`. Actors, events
and requirements are stored in sorted order, so the order in a file does not matter.
`ExperimentSpec.experiment_hash()` combines the scenario hash with the fault
configuration and is private.

### Serialisation

`autotrace_ai.schemas.io` reads and writes every model as UTF-8 JSON
(`load_json`, `save_json`, `from_json`, `to_json`, `load_scenario`). Example files
are in `configs/scenarios/`, `configs/controllers/` and `configs/faults/`. Scenarios
can also be built in code with `autotrace_ai.scenarios`.

### Cross-field validation

Beyond the per-field ranges in the tables, these rules are checked:

- **VehicleConfig**: the initial speed does not exceed the maximum speed.
- **SimulationConfig**: the control period is a whole multiple of the time step, and
  the duration is a whole multiple of the control period.
- **SafetyRequirement**: `no_collision` has no threshold; distance thresholds are in
  metres (at most 100), time-to-collision in seconds (at most 10) and time headway in
  seconds (at most 5).
- **ScenarioConfig**:
  - actor and requirement identifiers are unique;
  - every vehicle starts in an existing lane and is narrower than the lane;
  - vehicles in the same lane do not overlap at the start;
  - the controller set speed, acceleration limit and AEB deceleration do not exceed
    the ego vehicle's limits;
  - every event refers to an existing actor and starts before the scenario ends;
  - an actor has no two events of the same kind at the same time;
  - a speed change alters the speed, stays within the actor's maximum speed and does
    not demand more acceleration or deceleration than the actor's limits;
  - a lane change goes to an adjacent, existing lane, ends before the scenario ends
    and does not overlap another lane change of the same actor;
  - `emergency_braking` has a vehicle ahead in the ego lane braking at 4 m/s² or more;
  - `cut_in` has an actor changing into the ego lane;
  - `stop_and_go` has a vehicle ahead in the ego lane that slows down and speeds up;
  - background actors do not count for the three scenario-type rules above, so removing
    them (`without_background()`) always leaves a valid scenario.
- **ControllerParameters**: the AEB deceleration is at least the ACC deceleration
  limit, and the standstill hold deceleration is at most the ACC limit.
- **VehicleObservation**: lead distance and relative speed are present exactly when a
  lead is detected.
- **SimulationResult** and **GroundTruthTrace**: step indices are consecutive from 0
  and times increase strictly. A collision time is present exactly when the run ended
  in a collision.
- **FaultConfig**: each fault type takes exactly its own parameter; the bias is not
  zero; nominal operation has no parameters.
- **ExperimentSpec**: the fault activates before the scenario ends.
- **Intervention**: each component at most once; stored sorted.
- **SignalTrace**: step indices are consecutive from 0 and times increase strictly.
- **WorldState**: the ego state is named `ego` and actor identifiers are unique.
- **SafetyMetricResult**: a violation time is present exactly when the requirement is
  not satisfied; value and unit are given together.

## Public schemas

Readable by every component.

### ScenarioConfig

A complete, validated driving scenario.

| Field | Type | Unit | Constraints | Default | Description |
|---|---|---|---|---|---|
| `schema_version` | 1 | - | - | `1` | Schema version of this file. |
| `name` | string | - | matches `^[a-z][a-z0-9_]{0,63}$` | required | Short label. Not part of the hash. |
| `description` | string | - | length ≤ 500 | `""` | Free text. Not part of the hash. |
| `scenario_type` | ScenarioType | - | - | required | Kind of scenario; selects extra checks. |
| `lane_count` | int | - | ≥ 1, ≤ 6 | required | Number of lanes. |
| `lane_width_m` | float | m | ≥ 2.5, ≤ 4.5 | `3.5` | Width of each lane. |
| `ego` | VehicleConfig | - | - | required | The vehicle under test. |
| `actors` | list of TrafficActorConfig | - | length ≥ 1, length ≤ 20 | required | Traffic actors. Stored sorted by actor_id. |
| `events` | list of SpeedChangeEvent or LaneChangeEvent | - | length ≥ 1, length ≤ 100 | required | Scripted events. Stored sorted by start time. |
| `simulation` | SimulationConfig | - | - | required | Timing and seed. |
| `controller` | ControllerConfig | - | - | required | Controller under test. |
| `safety_requirements` | list of SafetyRequirement | - | length ≥ 1, length ≤ 20 | required | Requirements the run is judged against. |

### VehicleConfig

Geometry, performance limits and initial state of one vehicle.

| Field | Type | Unit | Constraints | Default | Description |
|---|---|---|---|---|---|
| `length_m` | float | m | ≥ 2, ≤ 20 | `5.0` | Overall length. |
| `width_m` | float | m | ≥ 1, ≤ 3 | `2.0` | Overall width. |
| `max_speed_mps` | float | m/s | > 0, ≤ 70 | `50.0` | Highest reachable speed. |
| `max_acceleration_mps2` | float | m/s² | > 0, ≤ 6 | `3.0` | Highest forward acceleration. |
| `max_deceleration_mps2` | float | m/s² | > 0, ≤ 12 | `9.0` | Highest braking deceleration, as a magnitude. |
| `initial_position_m` | float | m | ≥ 0, ≤ 10000 | required | Initial position of the vehicle centre along the road. |
| `initial_lane_index` | int | - | ≥ 0, ≤ 5 | required | Initial lane; 0 is the rightmost lane. |
| `initial_speed_mps` | float | m/s | ≥ 0, ≤ 70 | required | Initial speed along the road. |

### TrafficActorConfig

A scripted traffic vehicle.

| Field | Type | Unit | Constraints | Default | Description |
|---|---|---|---|---|---|
| `actor_id` | string | - | matches `^[a-z][a-z0-9_]{0,31}$` | required | Unique identifier. 'ego' is reserved. |
| `vehicle` | VehicleConfig | - | - | required | The actor's vehicle. |
| `background` | bool | - | - | `false` | Optional background traffic. The scenario-type rule ignores it, and scenario minimization may remove it together with its events. |

### ScenarioEvent

Fields shared by all scripted events. Use one of the concrete event models.

| Field | Type | Unit | Constraints | Default | Description |
|---|---|---|---|---|---|
| `actor_id` | string | - | matches `^[a-z][a-z0-9_]{0,31}$` | required | Traffic actor the event applies to. |
| `start_time_s` | float | s | ≥ 0, ≤ 300 | required | Simulation time at which the event starts. |

### SpeedChangeEvent

The actor changes speed at a constant rate until it reaches the target speed.

| Field | Type | Unit | Constraints | Default | Description |
|---|---|---|---|---|---|
| `actor_id` | string | - | matches `^[a-z][a-z0-9_]{0,31}$` | required | Traffic actor the event applies to. |
| `start_time_s` | float | s | ≥ 0, ≤ 300 | required | Simulation time at which the event starts. |
| `event_type` | "speed_change" | - | - | `"speed_change"` | Selects this event model. |
| `target_speed_mps` | float | m/s | ≥ 0, ≤ 70 | required | Speed to reach. |
| `acceleration_mps2` | float | m/s² | > 0, ≤ 12 | required | Rate of the speed change, as a magnitude. The direction follows from the target speed. |

### LaneChangeEvent

The actor moves to an adjacent lane over a fixed duration.

| Field | Type | Unit | Constraints | Default | Description |
|---|---|---|---|---|---|
| `actor_id` | string | - | matches `^[a-z][a-z0-9_]{0,31}$` | required | Traffic actor the event applies to. |
| `start_time_s` | float | s | ≥ 0, ≤ 300 | required | Simulation time at which the event starts. |
| `event_type` | "lane_change" | - | - | `"lane_change"` | Selects this event model. |
| `target_lane_index` | int | - | ≥ 0, ≤ 5 | required | Lane to move to. |
| `duration_s` | float | s | ≥ 1, ≤ 10 | required | Time the lane change takes. |

### SimulationConfig

Timing and seed of a simulation run.

| Field | Type | Unit | Constraints | Default | Description |
|---|---|---|---|---|---|
| `duration_s` | float | s | > 0, ≤ 300 | required | Simulated time of the scenario. |
| `time_step_s` | float | s | ≥ 0.001, ≤ 0.1 | required | Physics integration step. |
| `control_period_s` | float | s | ≥ 0.001, ≤ 1 | required | Interval between controller updates. A whole multiple of time_step_s. |
| `seed` | int | - | ≥ 0, ≤ 4294967295 | required | Seed for all random generators of the run. |

### ControllerConfig

The controller under test in a scenario: its set speed and its tuning.

| Field | Type | Unit | Constraints | Default | Description |
|---|---|---|---|---|---|
| `controller_type` | "acc_aeb" | - | - | `"acc_aeb"` | Controller family: adaptive cruise with AEB. |
| `desired_speed_mps` | float | m/s | > 0, ≤ 70 | required | Set speed: cruise speed when no lead vehicle constrains the ego. |
| `parameters` | ControllerParameters | - | - | required | Tuning of the controller. |

### ControllerParameters

A named tuning of the simulation-only ACC/AEB controller, such as ``v1_clean``.

| Field | Type | Unit | Constraints | Default | Description |
|---|---|---|---|---|---|
| `name` | string | - | matches `^[a-z][a-z0-9_]{0,31}$` | required | Name of this tuning, for example 'v1_clean'. Part of the scenario hash. |
| `time_headway_s` | float | s | ≥ 0.5, ≤ 5 | required | Desired time gap to the lead. |
| `standstill_distance_m` | float | m | ≥ 1, ≤ 10 | required | Desired bumper-to-bumper gap at standstill. |
| `speed_gain_per_s` | float | 1/s | > 0, ≤ 5 | required | Gain on the cruise speed error. |
| `gap_gain_per_s2` | float | 1/s² | > 0, ≤ 5 | required | Gain on the gap error. |
| `relative_speed_gain_per_s` | float | 1/s | ≥ 0, ≤ 5 | required | Gain on the relative speed to the lead. |
| `max_acceleration_mps2` | float | m/s² | > 0, ≤ 6 | required | Largest acceleration the ACC may command. |
| `max_deceleration_mps2` | float | m/s² | > 0, ≤ 12 | required | Largest deceleration the ACC may command, a magnitude. |
| `max_jerk_mps3` | float | m/s³ | > 0, ≤ 50 | required | Largest change of the command per second, in both directions. Not applied while emergency braking is active. |
| `standstill_speed_mps` | float | m/s | > 0, ≤ 1 | required | Speed at or below which the ego counts as stopped. |
| `standstill_hold_deceleration_mps2` | float | m/s² | > 0, ≤ 5 | required | Brake command that holds the stopped ego, a magnitude. |
| `drive_off_acceleration_mps2` | float | m/s² | > 0, ≤ 2 | required | Smallest ACC request that ends a standstill and drives off. |
| `aeb_enabled` | bool | - | - | `true` | Whether the AEB supervisor runs. |
| `aeb_ttc_threshold_s` | float | s | > 0, ≤ 10 | required | AEB triggers when the perceived time-to-collision is at or below this. |
| `aeb_trigger_deceleration_mps2` | float | m/s² | > 0, ≤ 12 | required | AEB triggers when the deceleration needed to stop the closing before the distance margin is used up reaches this, a magnitude. |
| `aeb_deceleration_mps2` | float | m/s² | > 0, ≤ 12 | required | Brake command while AEB is active, a magnitude. |
| `aeb_min_closing_speed_mps` | float | m/s | > 0, ≤ 10 | required | AEB considers a lead only if it closes faster than this. |
| `aeb_distance_margin_m` | float | m | ≥ 0, ≤ 10 | required | Gap the AEB tries to keep when computing needed deceleration. |

### SafetyRequirement

One requirement a run must satisfy.

| Field | Type | Unit | Constraints | Default | Description |
|---|---|---|---|---|---|
| `requirement_id` | string | - | matches `^SR-[0-9]{3}$` | required | Identifier, for example SR-001. |
| `description` | string | - | length ≥ 1, length ≤ 200 | required | What must hold. |
| `metric` | SafetyMetric | - | - | required | Quantity that is constrained. |
| `threshold` | float or null | - | > 0 | `null` | Lower limit for the metric, in `unit`. Omitted for no_collision. |
| `unit` | Unit or null | - | - | `null` | SI unit of `threshold`. Must match the metric. |

### VehicleObservation

What the controller is given: ego speed and the vehicle ahead in its lane.

| Field | Type | Unit | Constraints | Default | Description |
|---|---|---|---|---|---|
| `ego_speed_mps` | float | m/s | ≥ 0, ≤ 100 | required | Measured ego speed. |
| `lead_detected` | bool | - | - | required | Whether a vehicle ahead is detected. |
| `lead_distance_m` | float or null | m | ≥ 0, ≤ 500 | `null` | Perceived bumper-to-bumper gap to the lead. Null if none is detected. |
| `lead_relative_speed_mps` | float or null | m/s | ≥ -100, ≤ 100 | `null` | Perceived lead speed minus ego speed; negative while closing. Null if no lead is detected. |

### ControllerAction

The command issued by the controller, before any actuation fault.

| Field | Type | Unit | Constraints | Default | Description |
|---|---|---|---|---|---|
| `acceleration_mps2` | float | m/s² | ≥ -12, ≤ 6 | required | Commanded acceleration; negative to brake. |
| `steering_angle_rad` | float | rad | ≥ -0.7, ≤ 0.7 | `0.0` | Commanded front-wheel angle; positive is left. |

### ControllerStatus

Internal state the controller reports with each command, as an on-board log would.

| Field | Type | Unit | Constraints | Default | Description |
|---|---|---|---|---|---|
| `state` | ControllerState | - | - | required | State after this step's transition. |
| `acc_request_mps2` | float | m/s² | ≥ -12, ≤ 6 | required | Adaptive cruise request, within the ACC's own acceleration limits. |
| `requested_acceleration_mps2` | float | m/s² | ≥ -12, ≤ 6 | required | Request after arbitration (AEB, standstill hold or ACC), before the jerk limit. |
| `aeb_active` | bool | - | - | required | Whether emergency braking is commanded at this step. |
| `perceived_ttc_s` | float or null | s | ≥ 0 | `null` | Time-to-collision computed from the observation. Null when no lead is detected or the lead is not closing faster than the AEB minimum closing speed. |
| `estimated_lead_acceleration_mps2` | float or null | m/s² | - | `null` | Lead acceleration estimated from consecutive observations; negative while braking. Null when no lead is detected. Unbounded, because a perception error can produce any value. |

### EgoState

Motion of the vehicle under test, as measured by its own odometry.

| Field | Type | Unit | Constraints | Default | Description |
|---|---|---|---|---|---|
| `position_m` | float | m | ≥ 0, ≤ 100000 | required | Position of the vehicle centre along the road. |
| `lane_index` | int | - | ≥ 0, ≤ 5 | required | Current lane; 0 is rightmost. |
| `speed_mps` | float | m/s | ≥ 0, ≤ 100 | required | Speed along the road. |
| `acceleration_mps2` | float | m/s² | ≥ -15, ≤ 15 | required | Measured acceleration; negative while braking. |

### TelemetrySample

Everything recorded on the public channel at one control step.

| Field | Type | Unit | Constraints | Default | Description |
|---|---|---|---|---|---|
| `step_index` | int | - | ≥ 0 | required | Control step number, starting at 0. |
| `time_s` | float | s | ≥ 0, ≤ 300 | required | Simulation time of the sample. |
| `ego` | EgoState | - | - | required | Measured ego motion. |
| `observation` | VehicleObservation | - | - | required | Observation given to the controller. |
| `action` | ControllerAction | - | - | required | Final command returned by the controller, after arbitration and limits. |
| `controller_status` | ControllerStatus or null | - | - | `null` | Controller state and intermediate requests. Null for controllers that report none. |

### ExperimentMetadata

Public description of a run, sufficient to reproduce it.

| Field | Type | Unit | Constraints | Default | Description |
|---|---|---|---|---|---|
| `schema_version` | 1 | - | - | `1` | Schema version. |
| `run_id` | string | - | matches `^[A-Za-z0-9][A-Za-z0-9_-]{0,63}$` | required | Opaque run identifier. Must not encode the fault. |
| `scenario_name` | string | - | length ≥ 1, length ≤ 64 | required | Scenario label. |
| `scenario_type` | ScenarioType | - | - | required | Kind of scenario. |
| `scenario_hash` | string | - | matches `^[0-9a-f]{64}$` | required | Hash of the scenario configuration. |
| `seed` | int | - | ≥ 0, ≤ 4294967295 | required | Seed used by the run. |
| `backend_name` | string | - | length ≥ 1, length ≤ 64 | required | Simulation backend. |
| `backend_version` | string | - | length ≥ 1, length ≤ 64 | required | Backend version. |
| `autotrace_version` | string | - | length ≥ 1, length ≤ 64 | required | Package version. |
| `dependency_versions` | map of string to string | - | - | `{}` | Installed version of each relevant dependency. |
| `created_at_utc` | AwareDatetime | - | - | required | Wall-clock time the run started. |

### SimulationResult

The public record of one run: metadata plus the telemetry time series.

| Field | Type | Unit | Constraints | Default | Description |
|---|---|---|---|---|---|
| `schema_version` | 1 | - | - | `1` | Schema version. |
| `metadata` | ExperimentMetadata | - | - | required | Public run metadata. |
| `samples` | list of TelemetrySample | - | length ≥ 1 | required | Telemetry, one sample per control step, in time order. |
| `termination_reason` | TerminationReason | - | - | required | Why the run ended. |
| `collision_time_s` | float or null | s | ≥ 0, ≤ 300 | `null` | Time of the collision. Null unless the run ended in one. |

### FailureSignature

Compact description of a failed run, safe to give to a blind diagnosis.

| Field | Type | Unit | Constraints | Default | Description |
|---|---|---|---|---|---|
| `schema_version` | 1 | - | - | `1` | Schema version. |
| `run_id` | string | - | matches `^[A-Za-z0-9][A-Za-z0-9_-]{0,63}$` | required | Run the signature belongs to. |
| `scenario_hash` | string | - | matches `^[0-9a-f]{64}$` | required | Hash of the scenario that was run. |
| `scenario_type` | ScenarioType | - | - | required | Kind of scenario. |
| `failure_mode` | FailureMode | - | - | required | Most severe violation in the run. |
| `violated_requirement_ids` | list of string | - | length ≥ 1 | required | Violated requirements, sorted and unique. |
| `first_violation_time_s` | float | s | ≥ 0, ≤ 300 | required | Time of the earliest violation. |
| `ego_speed_at_violation_mps` | float | m/s | ≥ 0, ≤ 100 | required | Measured ego speed at the earliest violation. |
| `peak_deceleration_mps2` | float | m/s² | ≥ 0, ≤ 15 | required | Largest measured ego deceleration in the run, as a magnitude. |

### Intervention

Components that behave nominally in a run, whatever the hidden configuration says.

| Field | Type | Unit | Constraints | Default | Description |
|---|---|---|---|---|---|
| `restore_nominal` | list of Component | - | length ≤ 3 | `[]` | Components forced to nominal behaviour for the whole run. Stored sorted; each at most once. |

## Private ground-truth schemas

Never readable by blind diagnosis. See the visibility table above.

### FaultConfig

The fault injected into a run, or nominal operation.

| Field | Type | Unit | Constraints | Default | Description |
|---|---|---|---|---|---|
| `fault_type` | FaultType | - | - | required | Mechanism to inject; 'nominal' for none. |
| `activation_time_s` | float | s | ≥ 0, ≤ 300 | `0.0` | Simulation time from which the fault is active. 0 for nominal. |
| `delay_s` | float or null | s | > 0, ≤ 2 | `null` | Delay, for the two delay faults only. |
| `bias_m` | float or null | m | ≥ -20, ≤ 20 | `null` | Offset added to the observed distance, for the bias fault only. Positive makes the lead look farther away. Not zero. |

### ExperimentSpec

A scenario together with the fault to inject: the full, private recipe of a run.

| Field | Type | Unit | Constraints | Default | Description |
|---|---|---|---|---|---|
| `scenario` | ScenarioConfig | - | - | required | The public scenario. |
| `fault` | FaultConfig | - | - | required | The hidden fault. |

### ExperimentGroundTruth

The hidden label of a run, used only to score a finished diagnosis.

| Field | Type | Unit | Constraints | Default | Description |
|---|---|---|---|---|---|
| `schema_version` | 1 | - | - | `1` | Schema version. |
| `run_id` | string | - | matches `^[A-Za-z0-9][A-Za-z0-9_-]{0,63}$` | required | Run the label belongs to. |
| `scenario_hash` | string | - | matches `^[0-9a-f]{64}$` | required | Hash of the scenario that was run. |
| `experiment_hash` | string | - | matches `^[0-9a-f]{64}$` | required | Hash of scenario plus fault. |
| `fault` | FaultConfig | - | - | required | The fault that was configured. |
| `intervention` | Intervention | - | - | `{"restore_nominal": []}` | Components forced to nominal behaviour in this run. A configured fault on a restored component was not active. |

### ActorState

True motion of one vehicle at one instant.

| Field | Type | Unit | Constraints | Default | Description |
|---|---|---|---|---|---|
| `actor_id` | string | - | matches `^[a-z][a-z0-9_]{0,31}$` | required | 'ego' or a traffic actor identifier. |
| `position_m` | float | m | ≥ -1000, ≤ 100000 | required | Position of the vehicle centre along the road. |
| `lateral_position_m` | float | m | ≥ -50, ≤ 50 | required | Offset from the centre of lane 0; positive is left. |
| `lane_index` | int | - | ≥ 0, ≤ 5 | required | Lane the centre is in. |
| `speed_mps` | float | m/s | ≥ 0, ≤ 100 | required | Speed along the road. |
| `acceleration_mps2` | float | m/s² | ≥ -15, ≤ 15 | required | Acceleration actually applied; negative while braking. |
| `heading_rad` | float | rad | ≥ -3.1416, ≤ 3.1416 | `0.0` | Heading relative to the road direction. |

### WorldState

True state of every vehicle at one control step, as reported by the backend.

| Field | Type | Unit | Constraints | Default | Description |
|---|---|---|---|---|---|
| `step_index` | int | - | ≥ 0 | required | Control step number, starting at 0. |
| `time_s` | float | s | ≥ 0, ≤ 300 | required | Simulation time. |
| `ego` | ActorState | - | - | required | True state of the vehicle under test. |
| `actors` | list of ActorState | - | - | required | True state of every traffic actor. |
| `collision` | bool | - | - | `false` | Whether the ego is in a collision. |

### GroundTruthTrace

True kinematics of a whole run, aligned step by step with the telemetry.

| Field | Type | Unit | Constraints | Default | Description |
|---|---|---|---|---|---|
| `schema_version` | 1 | - | - | `1` | Schema version. |
| `run_id` | string | - | matches `^[A-Za-z0-9][A-Za-z0-9_-]{0,63}$` | required | Run the trace belongs to. |
| `samples` | list of WorldState | - | length ≥ 1 | required | One world state per control step, in time order. |

### SignalSample

The controller's signals at one control step, before and after the fault layer.

| Field | Type | Unit | Constraints | Default | Description |
|---|---|---|---|---|---|
| `step_index` | int | - | ≥ 0 | required | Control step number, starting at 0. |
| `time_s` | float | s | ≥ 0, ≤ 300 | required | Simulation time. |
| `true_observation` | VehicleObservation | - | - | required | Observation of a fault-free sensor, from the true state. |
| `perceived_observation` | VehicleObservation | - | - | required | Observation given to the controller, after any observation fault. |
| `commanded_action` | ControllerAction | - | - | required | Command issued by the controller. |
| `applied_action` | ControllerAction | - | - | required | Command sent to the simulator, after any actuation fault. Recorded also for the final step, where it was computed but not applied. |

### SignalTrace

True and perceived controller signals of a whole run, aligned with the telemetry.

| Field | Type | Unit | Constraints | Default | Description |
|---|---|---|---|---|---|
| `schema_version` | 1 | - | - | `1` | Schema version. |
| `run_id` | string | - | matches `^[A-Za-z0-9][A-Za-z0-9_-]{0,63}$` | required | Run the trace belongs to. |
| `samples` | list of SignalSample | - | length ≥ 1 | required | One sample per control step, in time order. |

### SafetyMetricResult

Outcome of one safety requirement for one run, computed from true kinematics.

| Field | Type | Unit | Constraints | Default | Description |
|---|---|---|---|---|---|
| `requirement_id` | string | - | matches `^SR-[0-9]{3}$` | required | Requirement that was evaluated. |
| `metric` | SafetyMetric | - | - | required | Metric of the requirement. |
| `satisfied` | bool | - | - | required | Whether the requirement held for the whole run. |
| `value` | float or null | - | - | `null` | Worst value of the metric over the run, in `unit`. Null if the metric has no value, for example no_collision. |
| `unit` | Unit or null | - | - | `null` | SI unit of `value`. |
| `first_violation_time_s` | float or null | s | ≥ 0, ≤ 300 | `null` | Time of the first violation. Null if satisfied. |

## Enumerations

### ScenarioType

Supported driving scenarios.

Values: `emergency_braking`, `cut_in`, `stop_and_go`

### SafetyMetric

Quantities a safety requirement can constrain.

Values: `no_collision`, `min_distance`, `min_time_to_collision`, `min_time_headway`

### Unit

SI units that a safety threshold can be expressed in.

Values: `m`, `s`

### TerminationReason

Why a run ended.

Values: `completed`, `collision`

### ControllerState

Operating state of the ACC/AEB controller.

Values: `free_driving`, `following`, `emergency_braking`, `stopped`

### FailureMode

The most severe way in which a run violated its requirements.

Values: `collision`, `distance_violation`, `time_to_collision_violation`, `time_headway_violation`

### FaultType

Nominal operation and the synthetic fault mechanisms that can be injected.

Values: `nominal`, `braking_response_delay`, `distance_observation_bias`, `relative_velocity_observation_delay`

### Component

Signal paths of the vehicle under test that an intervention can restore.

Values: `brake_actuation`, `distance_sensing`, `relative_speed_sensing`
