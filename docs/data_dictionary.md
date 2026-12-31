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

Enumerations spell units in ASCII: `Unit` has the values `m`, `s`, `m/s^2` and `m/s^3`.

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
| Telemetry table | `autotrace_ai.ground_truth.telemetry` | Execution layer, safety oracle. |
| Safety evaluation | `autotrace_ai.ground_truth.evaluation` | Execution layer, evaluator. |
| Fault labels | `autotrace_ai.ground_truth.faults` | Fault injection, offline scoring. |

`Intervention` is public: it names components, never a fault, so a blind
counterfactual may request one. `SignalSample` pairs the true and the perceived
observation, and the commanded and the applied command, so it is ground truth. The
`TelemetryTable` puts true and observed signals side by side, and the metric values of
a `SafetyEvaluation` are true distances and times, so both are ground truth. A blind
component learns about a failure only through the public `FailureSignature`, and
`Verdict` and `SafetyEvaluationConfig` are public too.

### Hashing

`ScenarioConfig.scenario_hash()` is the SHA-256 of the canonical JSON of the scenario
(sorted keys, compact separators), without `name` and `description`. Actors, events
and requirements are stored in sorted order, so the order in a file does not matter.
`ExperimentSpec.experiment_hash()` combines the scenario hash with the fault
configuration and is private.

### Serialisation

`autotrace_ai.schemas.io` reads and writes every model as UTF-8 JSON
(`load_json`, `save_json`, `from_json`, `to_json`, `load_scenario`). Example files
are in `configs/scenarios/`, `configs/controllers/`, `configs/faults/` and
`configs/safety/`. Scenarios
can also be built in code with `autotrace_ai.scenarios`.

### Cross-field validation

Beyond the per-field ranges in the tables, these rules are checked:

- **VehicleConfig**: the initial speed does not exceed the maximum speed.
- **SimulationConfig**: the control period is a whole multiple of the time step, and
  the duration is a whole multiple of the control period.
- **SafetyRequirement**: `no_collision` has no threshold; every other metric needs a
  threshold in its unit: `min_distance` in m (at most 100), `min_time_to_collision` in
  s (at most 10), `min_time_headway` in s (at most 5), `max_brake_response_time` in s
  (at most 10), `max_deceleration` in m/s^2 (at most 15), `max_jerk` in m/s^3 (at most
  500), `max_time_below_critical_ttc` in s (at most 300). `min_*` metrics are lower
  limits, `max_*` metrics upper limits.
- **RequirementSet**: requirement identifiers are unique; stored sorted.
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
- **SafetyMetricResult**: a violation time is present exactly when the status is
  `violated`; a value or threshold needs its unit.
- **FailureSignature**: the event pattern is in time order, and its requirement
  violations name exactly the violated requirements.
- **SignatureEvent**: `requirement_id` is set exactly for requirement violations.
- **TelemetryRow**: the target values are all present exactly when there is a target;
  observed lead values exactly when a lead is detected; ideal values together;
  controller state and AEB flag together; a collision partner only with a collision.
- **TelemetryTable**: step indices are consecutive from 0 and times increase strictly.
- **MetricValue**: a value is present exactly for the statuses `valid` and
  `lower_bound`.
- **SafetyMetrics**: a collision time is present exactly when there is a collision.
- **MinimizationAttempt**: reasons are present exactly if the attempt was not accepted, and
  a run exactly if the candidate was valid.
- **MinimizationResult**: the accepted attempts lead from the original to the minimized
  scenario, and the complexities and the status follow from the scenarios and attempts.
- **SystemVersion**: the basic pipeline has no options.
- **RegressionCase**: scenario hash, seed, signature and relevant requirements match the
  scenario; a failure signature is present exactly for a failure case.
- **RegressionComparison**: the outcome follows from the two runs, which are of one scenario.
- **SafetyEvaluation**: the verdict is `fail` exactly when a requirement is violated;
  `pass` needs metrics, at least one requirement and every requirement satisfied;
  `invalid` needs a reason; the first violation time is the earliest of the results.

## Telemetry signals

`TelemetryTable` holds one `TelemetryRow` per control step, so signals are sampled at
the control rate `1 / control_period_s`: 10 Hz in every sample scenario. A collision
ends a run at the physics step where it is detected, so the last interval of a
collision run can be shorter, by whole physics steps (0.05 s in the samples). The table
is built by `autotrace_ai.telemetry.recording.build_telemetry`.

*Tier* says whether the same value is also on the public channel (`SimulationResult`)
or only in ground truth. *Availability* says when the value is present; otherwise it is
null. The *target* is the nearest vehicle ahead in the ego's path, from true geometry;
the *lead* is what the controller's lane-based sensor reports. Definitions of the
geometry and of every safety metric are in `docs/safety_metrics.md`.

| Signal | Unit | Tier | Availability | Definition |
|---|---|---|---|---|
| `step_index` | - | public | always | Control step number, starting at 0. |
| `time_s` | s | public | always | Simulation time of the sample. |
| `ego_position_m` | m | public | always | True ego centre position along the road. |
| `ego_lateral_position_m` | m | ground truth | always | True ego centre offset from the centre of lane 0. |
| `ego_lane_index` | - | public | always | Lane the ego centre is in. |
| `ego_heading_rad` | rad | ground truth | always | True ego heading relative to the road. |
| `ego_speed_mps` | m/s | public | always | True ego speed along the road. |
| `ego_acceleration_mps2` | m/s² | public | always | Actual ego acceleration: change of the true speed over the preceding interval, divided by its length. 0 at step 0 by convention. |
| `target_id` | - | ground truth | when the ego has a target (a vehicle ahead in its path); else null | The ego's target: nearest vehicle ahead in its path. |
| `target_position_m` | m | ground truth | when the ego has a target (a vehicle ahead in its path); else null | True target centre position along the road. |
| `target_lateral_position_m` | m | ground truth | when the ego has a target (a vehicle ahead in its path); else null | True target centre offset from the centre of lane 0. |
| `target_speed_mps` | m/s | ground truth | when the ego has a target (a vehicle ahead in its path); else null | True target speed along the road. |
| `target_acceleration_mps2` | m/s² | ground truth | when the ego has a target (a vehicle ahead in its path); else null | Actual target acceleration, defined like ego_acceleration_mps2. |
| `true_distance_m` | m | ground truth | when the ego has a target (a vehicle ahead in its path); else null | True bumper-to-bumper clearance to the target, between the footprints' bounding boxes along the road. Negative if they overlap. |
| `true_relative_velocity_mps` | m/s | ground truth | when the ego has a target (a vehicle ahead in its path); else null | True target speed minus true ego speed; negative while closing. |
| `ideal_distance_m` | m | ground truth | when the run's signal trace is available and an ideal sensor reports a lead; else null | Gap to the lead as a fault-free sensor reported it, before any fault. |
| `ideal_relative_velocity_mps` | m/s | ground truth | when the run's signal trace is available and an ideal sensor reports a lead; else null | Relative speed of the lead as a fault-free sensor reported it, before any fault. |
| `observed_lead_detected` | - | public | always | Whether the controller's sensor reported a lead. |
| `observed_distance_m` | m | public | when the controller's sensor reports a lead; else null | Gap to the lead as the controller observed it, after any observation fault. |
| `observed_relative_velocity_mps` | m/s | public | when the controller's sensor reports a lead; else null | Relative speed of the lead as the controller observed it, after any fault. |
| `requested_acceleration_mps2` | m/s² | public | always | Acceleration the controller requested: its final command after arbitration and limits. Recorded also at the final step, where it was not applied. |
| `applied_acceleration_mps2` | m/s² | ground truth | when the run's signal trace is available; else null | Command that reached the vehicle, after any actuation fault. |
| `controller_state` | - | public | when the controller reports its status (the ACC/AEB controller does) | Controller state after this step's transition. |
| `aeb_active` | - | public | when the controller reports its status (the ACC/AEB controller does) | Whether emergency braking was commanded at this step. |
| `collision` | - | ground truth | always | Whether the simulator reports the ego in a collision. Only the final sample of a run can be true. |
| `collision_actor_id` | - | ground truth | when collision is true; else null | Collision partner: the vehicle whose footprint is nearest the ego's. |
| `events_started` | - | public | always; empty at most steps | Scripted scenario events that started since the previous sample, as '<actor_id>:<event_type>'. |

## Public schemas

Readable by every component.

### AgentRecord

The complete public record of an agent investigation. Contains no hidden information.

| Field | Type | Unit | Constraints | Default | Description |
|---|---|---|---|---|---|
| `schema_version` | 1 | - | - | `1` | Schema version. |
| `record_id` | string | - | matches `^[A-Za-z0-9][A-Za-z0-9_-]{0,63}$` | required | Follows from the request, the run and the settings. |
| `created_at_utc` | AwareDatetime | - | - | required | When it was started. |
| `autotrace_version` | string | - | length ≤ 64 | required | Package version. |
| `request` | string | - | length ≥ 1, length ≤ 2000 | required | What the user asked. |
| `config` | AgentConfig | - | - | required | Limits. |
| `policy` | PolicyKind | - | - | required | Who made the choices. |
| `usage` | ModelUsage or null | - | - | `null` | Language model usage. Null without one. |
| `interpretation` | RequestInterpretation | - | - | required | How the request was understood. |
| `selected_run_id` | string or null | - | - | required | The run that was looked into, if any. |
| `tool_results` | list of ToolResult | - | - | required | Every tool call, in order. |
| `hypotheses` | list of HypothesisState | - | - | required | Hypotheses with their status. |
| `approvals` | list of ApprovalRecord | - | - | required | Approvals asked for. |
| `findings` | list of AgentFinding | - | - | required | Findings that passed the check. |
| `rejected_findings` | list of RejectedFinding | - | - | required | Drafts that failed the check, for review. Not findings. |
| `notices` | list of string | - | - | required | Refusals, failures and other limits met. |
| `iterations` | int | - | ≥ 0 | required | Passes of the experiment loop. |
| `status` | InvestigationStatus | - | - | required | How it ended. |

### AgentConfig

Limits of an agent investigation.

| Field | Type | Unit | Constraints | Default | Description |
|---|---|---|---|---|---|
| `schema_version` | 1 | - | - | `1` | Schema version. |
| `max_simulations` | int | - | ≥ 0, ≤ 200 | `20` | Budget of simulations, reproductions included. |
| `max_iterations` | int | - | ≥ 1, ≤ 50 | `10` | Most passes of the experiment loop. |
| `approval_per_call` | int | - | ≥ 1 | `5` | A single call that may use more simulations than this needs approval. |
| `approval_total` | int | - | ≥ 1 | `10` | So does any call that may take the total beyond this, once. |
| `minimization_simulations` | int | - | ≥ 1, ≤ 200 | `12` | Simulations a minimization asks for by default. |
| `fall_back_to_rules` | bool | - | - | `true` | Whether the fixed rules take over when the language model fails. If not, the investigation stops with what it has. |

### ModelUsage

What the language model was used for.

| Field | Type | Unit | Constraints | Default | Description |
|---|---|---|---|---|---|
| `model` | string | - | length ≤ 100 | required | Model name. |
| `calls` | int | - | ≥ 0 | required | Requests sent, repeats included. |
| `input_tokens` | int | - | ≥ 0 | required | Tokens sent, as reported by the provider. |
| `output_tokens` | int | - | ≥ 0 | required | Tokens received, as reported. |
| `cost_usd` | float or null | - | ≥ 0 | required | Cost as reported by the provider. Null if it reports none. |

### RequestInterpretation

A user request as a structured task.

| Field | Type | Unit | Constraints | Default | Description |
|---|---|---|---|---|---|
| `goal` | Goal | - | - | required | What the user wants. |
| `run_id` | string or null | - | - | `null` | Run named in the request. Null if none was named. |
| `scenario_type` | ScenarioType or null | - | - | `null` | Scenario type the request is limited to, if any. |
| `failure_mode` | FailureMode or null | - | - | `null` | Failure mode the request is limited to, if any. |
| `components` | list of Component | - | length ≤ 3 | `[]` | Components to test. Empty for all. |
| `also_minimize` | bool | - | - | `false` | Whether to minimize the scenario after investigating. |
| `refusals` | list of RefusalReason | - | - | `[]` | Parts of the request that are not done. |

### ToolCall

A request to run one tool. The arguments are validated by the tool.

| Field | Type | Unit | Constraints | Default | Description |
|---|---|---|---|---|---|
| `tool` | ToolName | - | - | required | The tool. |
| `arguments` | map of string to JsonValue | - | - | `{}` | Its arguments. |

### ToolResult

What a tool returned.

| Field | Type | Unit | Constraints | Default | Description |
|---|---|---|---|---|---|
| `call` | ToolCall | - | - | required | The request. |
| `status` | ToolStatus | - | - | required | What came of it. |
| `message` | string | - | length ≤ 600 | `""` | Reason or short summary. |
| `evidence` | list of EvidenceItem | - | - | `[]` | Returned values. |
| `run_ids` | list of string | - | - | `[]` | Runs listed or simulated, in order. |
| `hypotheses` | list of HypothesisState | - | - | `[]` | All hypotheses with their status, for hypothesis tools. |
| `effect` | EvidenceEffect or null | - | - | `null` | What a counterfactual did to the failure. |
| `simulations_used` | int | - | ≥ 0 | `0` | Simulations run by the call. |

### EvidenceItem

One value that a tool returned for one run.

| Field | Type | Unit | Constraints | Default | Description |
|---|---|---|---|---|---|
| `run_id` | string | - | matches `^[A-Za-z0-9][A-Za-z0-9_-]{0,63}$` | required | The run. For figures of a whole record (a regression report), its identifier. |
| `metric` | string | - | matches `^[A-Za-z][A-Za-z0-9_.-]{0,99}$` | required | Name of the metric. |
| `value` | float or string | - | - | required | The value, in `unit` if it is a quantity. |
| `unit` | string or null | - | length ≤ 8 | `null` | SI unit, if any. |
| `source` | ToolName | - | - | required | Tool that returned it. |

### EvidenceRef

A reference to an evidence item.

| Field | Type | Unit | Constraints | Default | Description |
|---|---|---|---|---|---|
| `run_id` | string | - | matches `^[A-Za-z0-9][A-Za-z0-9_-]{0,63}$` | required | Run the metric belongs to. |
| `metric` | string | - | matches `^[A-Za-z][A-Za-z0-9_.-]{0,99}$` | required | Name of the metric, exactly as returned. |

### HypothesisState

A hypothesis with the status that the counterfactual engine derived.

| Field | Type | Unit | Constraints | Default | Description |
|---|---|---|---|---|---|
| `hypothesis` | Hypothesis | - | - | required | The candidate mechanism. |
| `status` | FindingStatus | - | - | required | `hypothesis` until it was tested. |
| `run_ids` | list of string | - | - | `[]` | Runs the status is based on. |

### ExperimentDecision

The next experiment, or the decision to stop.

| Field | Type | Unit | Constraints | Default | Description |
|---|---|---|---|---|---|
| `call` | ToolCall or null | - | - | required | The experiment. Null to stop. |
| `reason` | string | - | length ≥ 1, length ≤ 300 | required | Why. |

### ApprovalRequest

An expensive experiment that waits for a person.

| Field | Type | Unit | Constraints | Default | Description |
|---|---|---|---|---|---|
| `call` | ToolCall | - | - | required | The experiment. |
| `max_simulations` | int | - | ≥ 1 | required | Most simulations it may use. |
| `remaining_simulations` | int | - | ≥ 0 | required | What is left of the budget. |
| `reason` | string | - | length ≤ 300 | required | Why approval is needed. |

### ApprovalRecord

The answer to an approval request.

| Field | Type | Unit | Constraints | Default | Description |
|---|---|---|---|---|---|
| `request` | ApprovalRequest | - | - | required | What was asked. |
| `approved` | bool | - | - | required | Whether a person, or a stated setting, agreed. |

### AgentFinding

One statement with the evidence it rests on.

| Field | Type | Unit | Constraints | Default | Description |
|---|---|---|---|---|---|
| `kind` | ClaimKind | - | - | required | What is claimed. |
| `statement` | string | - | length ≥ 1, length ≤ 500 | required | The statement. |
| `hypothesis_id` | string or null | - | - | `null` | The hypothesis. Null exactly for observations. |
| `evidence` | list of EvidenceRef | - | - | required | Run identifiers and metric names the statement rests on. |

### RejectedFinding

A drafted finding that failed the check and was not used.

| Field | Type | Unit | Constraints | Default | Description |
|---|---|---|---|---|---|
| `finding` | AgentFinding | - | - | required | The draft. |
| `problems` | list of string | - | length ≥ 1 | required | What was wrong. |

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
| `threshold` | float or null | - | > 0 | `null` | Limit for the metric, in `unit`: a lower limit for min_* metrics, an upper limit for max_* metrics. Omitted for no_collision. |
| `unit` | Unit or null | - | - | `null` | SI unit of `threshold`. Must match the metric. |

### RequirementSet

A named set of safety requirements, to judge runs against instead of the scenario's own.

| Field | Type | Unit | Constraints | Default | Description |
|---|---|---|---|---|---|
| `schema_version` | 1 | - | - | `1` | Schema version of this file. |
| `name` | string | - | matches `^[a-z][a-z0-9_]{0,63}$` | required | Short label. |
| `description` | string | - | length ≤ 500 | `""` | Free text. |
| `requirements` | list of SafetyRequirement | - | length ≥ 1, length ≤ 20 | required | The requirements. Stored sorted by identifier. |

### SafetyEvaluationConfig

Settings of the deterministic safety oracle: research assumptions, not standards.

| Field | Type | Unit | Constraints | Default | Description |
|---|---|---|---|---|---|
| `schema_version` | 1 | - | - | `1` | Schema version of this file. |
| `name` | string | - | matches `^[a-z][a-z0-9_]{0,31}$` | `"eval_v1"` | Name of these settings, recorded with every evaluation. |
| `lateral_overlap_margin_m` | float | m | ≥ 0, ≤ 2 | `0.0` | Extra lateral distance at which another vehicle counts as in the ego's path. 0 means the vehicles' footprints must overlap laterally. |
| `ttc_min_closing_speed_mps` | float | m/s | > 0, ≤ 5 | `0.1` | Time-to-collision is defined only while the ego closes on its target faster than this. |
| `critical_ttc_s` | float | s | > 0, ≤ 10 | `1.5` | Time-to-collision below which time is counted as critical exposure. |
| `headway_min_speed_mps` | float | m/s | > 0, ≤ 10 | `1.0` | Time headway is defined only while the ego is at least this fast. |
| `brake_stimulus_deceleration_mps2` | float | m/s² | > 0, ≤ 12 | `2.0` | A target braking at least this hard, as a magnitude, is a braking stimulus for the brake response time. |
| `brake_response_deceleration_mps2` | float | m/s² | > 0, ≤ 12 | `0.5` | The ego has responded to a stimulus once its true deceleration, as a magnitude, reaches this. |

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
| `affected_actor_id` | string or null | - | - | `null` | Vehicle involved in the most severe violation: the collision partner, or the ego's target when it occurred. Null if the violation involves no other vehicle, for example a jerk limit. |
| `ego_speed_at_violation_mps` | float | m/s | ≥ 0, ≤ 100 | required | Measured ego speed at the earliest violation. |
| `peak_deceleration_mps2` | float | m/s² | ≥ 0, ≤ 15 | required | Largest measured ego deceleration in the run, as a magnitude. |
| `event_pattern` | list of SignatureEvent | - | length ≤ 500 | `[]` | Scenario events, controller state changes, AEB activations and releases, requirement violations and the collision, in time order. |

### SignatureEvent

One event in the sequence that led to a failure.

| Field | Type | Unit | Constraints | Default | Description |
|---|---|---|---|---|---|
| `time_s` | float | s | ≥ 0, ≤ 300 | required | Simulation time of the event. |
| `kind` | SignatureEventKind | - | - | required | Kind of event. |
| `actor_id` | string or null | - | - | `null` | Other vehicle involved: the scripted actor of a scenario event, the collision partner, or the ego's target at a violation. Null if none. |
| `detail` | string | - | length ≤ 64 | `""` | Kind-specific detail, see above. |
| `requirement_id` | string or null | - | - | `null` | Violated requirement. Set exactly for requirement violations. |

### Intervention

Components that behave nominally in a run, whatever the hidden configuration says.

| Field | Type | Unit | Constraints | Default | Description |
|---|---|---|---|---|---|
| `restore_nominal` | list of Component | - | length ≤ 3 | `[]` | Components forced to nominal behaviour for the whole run. Stored sorted; each at most once. |

### BaseScenario

One sampled point of a scenario type's parameter space.

| Field | Type | Unit | Constraints | Default | Description |
|---|---|---|---|---|---|
| `base_scenario_id` | string | - | matches `^[a-z]{2}_[0-9a-f]{12}$` | required | Type code and the first 12 hex digits of the hash of type and parameters. |
| `scenario_type` | ScenarioType | - | - | required | Kind of scenario. |
| `sampling_method` | SamplingMethod | - | - | required | How the point was drawn. |
| `parameters` | map of string to float | - | length ≥ 1 | required | Sampled parameter values, keyed by name. Every name ends in its unit suffix, for example initial_gap_m. |

### DatasetManifest

Public description of a dataset: what it contains and how it is partitioned.

| Field | Type | Unit | Constraints | Default | Description |
|---|---|---|---|---|---|
| `schema_version` | 1 | - | - | `1` | Schema version. |
| `name` | string | - | matches `^[a-z][a-z0-9_]{0,63}$` | required | Dataset name, unique within its store. |
| `description` | string | - | length ≤ 500 | `""` | Free text. |
| `created_at_utc` | AwareDatetime | - | - | required | When the dataset was registered. |
| `autotrace_version` | string | - | length ≥ 1, length ≤ 64 | required | Package version. |
| `simulator_name` | string | - | length ≥ 1, length ≤ 64 | required | Simulation backend. |
| `simulator_version` | string | - | length ≥ 1, length ≤ 64 | required | Backend version. |
| `oracle_config_name` | string | - | length ≥ 1, length ≤ 32 | required | Safety oracle settings the runs were judged by. |
| `oracle_config_hash` | string | - | matches `^[0-9a-f]{64}$` | required | Hash of those settings. |
| `requirement_set_name` | string | - | length ≥ 1, length ≤ 64 | required | Requirement set the runs were judged against; 'scenario' for each scenario's own requirements. |
| `run_count` | int | - | ≥ 0 | required | Number of runs in the dataset. |
| `partitions` | map of PartitionName to PartitionContents | - | - | required | Contents of each partition. |

### PartitionContents

The base scenarios and runs of one partition of a dataset.

| Field | Type | Unit | Constraints | Default | Description |
|---|---|---|---|---|---|
| `base_scenario_ids` | list of string | - | - | `[]` | Base scenarios in the partition, sorted. |
| `run_ids` | list of string | - | - | `[]` | Runs in the partition, sorted. |

### Investigation

A diagnosis of one failed run. Written by the blind side; filled in from Phase 8.

| Field | Type | Unit | Constraints | Default | Description |
|---|---|---|---|---|---|
| `investigation_id` | string | - | matches `^[A-Za-z0-9][A-Za-z0-9_-]{0,63}$` | required | Opaque identifier of the investigation. |
| `target_run_id` | string | - | matches `^[A-Za-z0-9][A-Za-z0-9_-]{0,63}$` | required | The failed run under investigation. |
| `created_at_utc` | AwareDatetime | - | - | required | When the investigation was opened. |
| `hypothesis` | string | - | length ≥ 1, length ≤ 500 | required | Candidate failure mechanism, in words. |
| `finding_status` | FindingStatus | - | - | `"hypothesis"` | Hypothesis until counterfactual evidence promotes or rejects it. |

### CounterfactualExperiment

One simulation requested by an investigation, and exactly what it changed.

| Field | Type | Unit | Constraints | Default | Description |
|---|---|---|---|---|---|
| `experiment_id` | string | - | matches `^[A-Za-z0-9][A-Za-z0-9_-]{0,63}$` | required | Opaque identifier of the experiment. |
| `investigation_id` | string | - | matches `^[A-Za-z0-9][A-Za-z0-9_-]{0,63}$` | required | Investigation that requested it. |
| `original_run_id` | string | - | matches `^[A-Za-z0-9][A-Za-z0-9_-]{0,63}$` | required | Run whose scenario and seed are re-used. |
| `purpose` | ExperimentPurpose | - | - | `"component_repair"` | Why the run was requested. |
| `hypothesis_id` | string or null | - | length ≤ 64 | `null` | Hypothesis it tests. Null for a reproduction. |
| `intervention` | Intervention | - | - | required | Components restored to nominal. |
| `environment_change` | EnvironmentChange or null | - | - | `null` | Change of the scenario. Set exactly for environment changes. |
| `reused_run` | bool | - | - | `false` | Whether an earlier run of the investigation with the same request was used instead of simulating again. |
| `counterfactual_run_id` | string or null | - | - | `null` | The resulting run. Null until it has been executed. |
| `created_at_utc` | AwareDatetime | - | - | required | When the experiment was requested. |

### EnvironmentChange

A change of the scenario that reduces its difficulty.

| Field | Type | Unit | Constraints | Default | Description |
|---|---|---|---|---|---|
| `kind` | EnvironmentChangeKind | - | - | required | What is changed. |
| `gap_increase_m` | float or null | m | > 0, ≤ 200 | `null` | For larger_initial_gap only. |
| `braking_scale` | float or null | - | > 0, < 1 | `null` | For gentler_braking only; a factor below 1. |

### InvestigationConfig

Settings of an investigation.

| Field | Type | Unit | Constraints | Default | Description |
|---|---|---|---|---|---|
| `schema_version` | 1 | - | - | `1` | Schema version. |
| `strategy` | InvestigationStrategy | - | - | `"rule_guided"` | Order of the tests. |
| `strategy_seed` | int | - | ≥ 0, ≤ 4294967295 | `0` | Seed of the random strategy. |
| `max_simulations` | int | - | ≥ 1, ≤ 100 | `10` | Budget: simulations the investigation may request, the reproduction included. |
| `test_pairs` | bool | - | - | `false` | Also repair pairs of components when no single repair removes the failure. |
| `test_scenario_difficulty` | bool | - | - | `true` | Also run the scenario with every component nominal. |
| `environment_changes` | list of EnvironmentChange | - | length ≤ 10 | `[]` | Easier scenarios to run as context, if any. |
| `stop_at_first_support` | bool | - | - | `false` | Stop once a repair removes the failure. Other factors then stay untested. |
| `max_unusable_runs` | int | - | ≥ 1, ≤ 100 | `2` | Stop after this many runs that could not be judged. |

### TelemetryIndicator

One telemetry value that raises, or does not raise, suspicion of a component.

| Field | Type | Unit | Constraints | Default | Description |
|---|---|---|---|---|---|
| `name` | string | - | length ≥ 1, length ≤ 64 | required | Name of the indicator. |
| `value` | float or null | - | - | `null` | Its value in `unit`. Null if undefined in this run. |
| `threshold` | float | - | > 0 | required | Level from which it is suspicious, in `unit`. |
| `unit` | string | - | length ≥ 1, length ≤ 8 | required | SI unit of value and threshold. |

### Hypothesis

A candidate failure mechanism, stated before it is tested.

| Field | Type | Unit | Constraints | Default | Description |
|---|---|---|---|---|---|
| `hypothesis_id` | string | - | matches `^h[0-9]{1,3}$` | required | Identifier within the investigation. |
| `kind` | HypothesisKind | - | - | required | What is claimed. |
| `components` | list of Component | - | length ≤ 2 | required | Suspected components, sorted. Empty for scenario_difficulty. |
| `statement` | string | - | length ≥ 1, length ≤ 300 | required | The claim to test, in words. Not a result. |
| `suspicion` | float | - | ≥ 0, ≤ 1 | required | How strongly telemetry points to it; only orders the tests, no probability. |
| `indicators` | list of TelemetryIndicator | - | - | `[]` | Telemetry the suspicion is based on. |

### ObservedRun

Everything the blind side receives about one executed run.

| Field | Type | Unit | Constraints | Default | Description |
|---|---|---|---|---|---|
| `result` | SimulationResult or null | - | - | required | Public record with telemetry. Null if the simulation failed. |
| `verdict` | Verdict | - | - | required | Verdict of the safety oracle. |
| `signature` | FailureSignature or null | - | - | `null` | Failure signature. Set exactly for the verdict fail. |
| `error` | string | - | length ≤ 500 | `""` | Why there is no result, if so. |

### RunSummary

Public outcome and telemetry figures of one run, for comparison.

| Field | Type | Unit | Constraints | Default | Description |
|---|---|---|---|---|---|
| `run_id` | string | - | matches `^[A-Za-z0-9][A-Za-z0-9_-]{0,63}$` | required | The run. |
| `scenario_hash` | string or null | - | - | required | Scenario run. Null without a result. |
| `seed` | int or null | - | ≥ 0, ≤ 4294967295 | required | Seed. Null without a result. |
| `verdict` | Verdict | - | - | required | Verdict of the safety oracle. |
| `failure_mode` | FailureMode or null | - | - | required | Most severe violation, if any. |
| `violated_requirement_ids` | list of string | - | - | required | Violated requirements, sorted. |
| `first_violation_time_s` | float or null | s | ≥ 0, ≤ 300 | required | Earliest violation, if any. |
| `collision_time_s` | float or null | s | ≥ 0, ≤ 300 | required | Time of the collision, if any. |
| `telemetry_digest` | string or null | - | - | required | Hash of the public telemetry. Equal hashes mean bit-identical telemetry. |
| `min_observed_distance_m` | float or null | m | - | required | Smallest observed gap, if any. |
| `min_perceived_ttc_s` | float or null | s | - | required | Smallest time-to-collision the controller perceived, if any. |
| `peak_deceleration_mps2` | float or null | m/s² | - | required | Largest measured deceleration. |
| `final_speed_mps` | float or null | m/s | - | required | Measured ego speed at the end. |
| `first_aeb_time_s` | float or null | s | - | required | When emergency braking first became active, if ever. |

### Evidence

The comparison of one counterfactual run with the original failed run.

| Field | Type | Unit | Constraints | Default | Description |
|---|---|---|---|---|---|
| `experiment_id` | string | - | matches `^[A-Za-z0-9][A-Za-z0-9_-]{0,63}$` | required | Experiment that produced it. |
| `hypothesis_id` | string | - | matches `^h[0-9]{1,3}$` | required | Hypothesis it bears on. |
| `purpose` | ExperimentPurpose | - | - | required | component_repair is a test; environment_change is context only. |
| `original` | RunSummary | - | - | required | The original failed run. |
| `counterfactual` | RunSummary | - | - | required | The counterfactual run. |
| `effect` | EvidenceEffect | - | - | required | What happened to the original failure. |
| `resolved_requirement_ids` | list of string | - | - | required | Violated originally, not violated now. Empty for unusable runs. |
| `introduced_requirement_ids` | list of string | - | - | required | Violated now, not violated originally. |
| `first_telemetry_difference_time_s` | float or null | s | ≥ 0, ≤ 300 | required | First time the public telemetry differed. Null if it never did or the run is unusable. |

### Finding

The status of one hypothesis after the investigation.

| Field | Type | Unit | Constraints | Default | Description |
|---|---|---|---|---|---|
| `hypothesis_id` | string | - | matches `^h[0-9]{1,3}$` | required | The hypothesis. |
| `status` | FindingStatus | - | - | required | supported_contributing_factor, not_supported or inconclusive. |
| `tested` | bool | - | - | required | Whether a component repair was run for it. |
| `run_ids` | list of string | - | - | required | Runs the status is based on: the original run and the repairs. |
| `explanation` | string | - | length ≥ 1, length ≤ 500 | required | Reason in words. |

### RunLink

Parent and child of a run derived from another one.

| Field | Type | Unit | Constraints | Default | Description |
|---|---|---|---|---|---|
| `parent_run_id` | string | - | matches `^[A-Za-z0-9][A-Za-z0-9_-]{0,63}$` | required | The original failed run. |
| `child_run_id` | string | - | matches `^[A-Za-z0-9][A-Za-z0-9_-]{0,63}$` | required | The run derived from it. |
| `experiment_id` | string | - | matches `^[A-Za-z0-9][A-Za-z0-9_-]{0,63}$` | required | Experiment that states what was changed. |
| `relation` | ExperimentPurpose | - | - | required | Why the child was run. |

### InvestigationResult

The complete public record of an investigation. Contains no hidden information.

| Field | Type | Unit | Constraints | Default | Description |
|---|---|---|---|---|---|
| `schema_version` | 1 | - | - | `1` | Schema version. |
| `investigation_id` | string | - | matches `^[A-Za-z0-9][A-Za-z0-9_-]{0,63}$` | required | Derived from the original telemetry, the scenario and the settings. |
| `created_at_utc` | AwareDatetime | - | - | required | When the investigation was started. |
| `config` | InvestigationConfig | - | - | required | Settings used. |
| `original` | RunSummary | - | - | required | The original failed run. |
| `reproduced` | bool | - | - | required | Whether the re-run gave bit-identical telemetry and the same verdict. |
| `hypotheses` | list of Hypothesis | - | - | required | Every hypothesis considered. |
| `experiments` | list of CounterfactualExperiment | - | length ≥ 1 | required | Every simulation requested, in order; the reproduction first. |
| `evidence` | list of Evidence | - | - | required | One entry per counterfactual run. |
| `findings` | list of Finding | - | - | required | One per hypothesis, in the same order. |
| `lineage` | list of RunLink | - | - | required | Parent and child of every derived run. |
| `simulations_used` | int | - | ≥ 1 | required | Simulations requested. |
| `termination` | InvestigationTermination | - | - | required | Why it stopped. |
| `conclusion` | Conclusion | - | - | required | Overall outcome. |
| `ambiguities` | list of string | - | - | `[]` | What the evidence leaves open, in words. |

### MinimizationConfig

Settings of a minimization. The defaults are project-specific research assumptions.

| Field | Type | Unit | Constraints | Default | Description |
|---|---|---|---|---|---|
| `schema_version` | 1 | - | - | `1` | Schema version. |
| `max_simulations` | int | - | ≥ 1, ≤ 1000 | `100` | Most simulations to run in total, the reproduction included. |
| `timing_tolerance_s` | float | s | ≥ 0, ≤ 10 | `0.5` | Largest accepted shift of the triggering event and of the delay from it to the violation. |
| `trailing_margin_s` | float | s | ≥ 0, ≤ 30 | `1.0` | Simulated time to keep after the last violation of the original. |
| `simplify_numbers` | bool | - | - | `false` | Whether to round numerical parameters after the structural reduction. |
| `max_numeric_simulations` | int | - | ≥ 1, ≤ 1000 | `40` | Most simulations for rounding numbers. They also count towards max_simulations. |

### TriggerEvent

The last scripted event of the affected actor before the violation.

| Field | Type | Unit | Constraints | Default | Description |
|---|---|---|---|---|---|
| `actor_id` | string | - | matches `^[a-z][a-z0-9_]{0,31}$` | required | The affected actor. |
| `event_type` | string | - | length ≤ 64 | required | speed_change or lane_change. |
| `time_s` | float | s | ≥ 0, ≤ 300 | required | When it started in the original run. |

### FailureCriterion

What a simplified scenario must reproduce to count as the same failure.

| Field | Type | Unit | Constraints | Default | Description |
|---|---|---|---|---|---|
| `failure_mode` | FailureMode | - | - | required | Most severe violation. |
| `violated_requirement_ids` | list of string | - | length ≥ 1 | required | Exactly these requirements must be violated. |
| `affected_actor_id` | string or null | - | - | required | Vehicle involved in the most severe violation. Null if there is none. |
| `trigger` | TriggerEvent or null | - | - | required | Scripted event the failure follows. Null if the affected actor had none before the violation, or if no actor is involved. |
| `delay_s` | float | s | ≥ 0, ≤ 300 | required | Time from the trigger, or from the start without one, to the most severe violation. |
| `event_sequence` | list of string | - | length ≥ 1 | required | AEB activations and releases, violations and the collision from the trigger to the most severe violation, with the actors involved, in order. |
| `timing_tolerance_s` | float | s | ≥ 0, ≤ 10 | required | Accepted shift of the trigger and of the delay. |

### ScenarioComplexity

Size of a scenario, counted in elements that a minimization could remove.

| Field | Type | Unit | Constraints | Default | Description |
|---|---|---|---|---|---|
| `optional_actors` | int | - | ≥ 0 | required | Traffic actors that are neither principal nor the affected actor. |
| `events` | int | - | ≥ 0 | required | Scripted events, essential ones included. |
| `configuration_elements` | int | - | ≥ 0 | required | Lanes beyond the first, optional settings that differ from their default, and 1 if the scenario runs on long after the failure. |

### MinimizationAttempt

One candidate simplification.

| Field | Type | Unit | Constraints | Default | Description |
|---|---|---|---|---|---|
| `attempt_id` | string | - | matches `^[A-Za-z0-9][A-Za-z0-9_-]{0,63}$` | required | Identifier of the attempt. |
| `phase` | MinimizationPhase | - | - | required | Part of the search. |
| `base_scenario_hash` | string | - | matches `^[0-9a-f]{64}$` | required | Scenario that was simplified. |
| `elements` | list of string | - | length ≥ 1 | required | Elements to remove, or the number to round. |
| `dependent_elements` | list of string | - | - | `[]` | Elements that had to go with them, e.g. a removed actor's events. |
| `description` | string | - | length ≤ 200 | `""` | Old and new number, if any. |
| `candidate_scenario_hash` | string or null | - | - | required | The simplified scenario. Null if it is not valid. |
| `outcome` | AttemptOutcome | - | - | required | What happened. |
| `run_id` | string or null | - | - | required | Run that decided it. Null if never executed. |
| `reused_run` | bool | - | - | `false` | Whether the run was made for an earlier, equal candidate. |
| `reasons` | list of string | - | - | `[]` | Why it was not accepted. Empty exactly if it was. |

### MinimizationResult

The public record of one minimization.

| Field | Type | Unit | Constraints | Default | Description |
|---|---|---|---|---|---|
| `schema_version` | 1 | - | - | `1` | Schema version. |
| `minimization_id` | string | - | matches `^[A-Za-z0-9][A-Za-z0-9_-]{0,63}$` | required | Follows from the failed run and the settings. |
| `created_at_utc` | AwareDatetime | - | - | required | Start of the minimization. |
| `config` | MinimizationConfig | - | - | required | Settings. |
| `original` | RunSummary | - | - | required | The failed run. |
| `reproduced` | bool | - | - | required | Whether it repeated bit for bit. |
| `criterion` | FailureCriterion | - | - | required | What had to be preserved. |
| `failure_horizon_s` | float | s | ≥ 0, ≤ 300 | required | Time after which nothing is needed for the failure. |
| `original_scenario` | ScenarioConfig | - | - | required | The scenario before. |
| `minimized_scenario` | ScenarioConfig | - | - | required | The scenario after. |
| `minimized_run` | RunSummary | - | - | required | Run of the minimized scenario; the reproduction if nothing was accepted. |
| `protected_elements` | list of string | - | - | required | Elements never removed. |
| `remaining_elements` | list of string | - | - | required | Unprotected elements that are still in the minimized scenario. |
| `attempts` | list of MinimizationAttempt | - | - | required | Every candidate, in order. |
| `original_complexity` | ScenarioComplexity | - | - | required | Complexity before. |
| `minimized_complexity` | ScenarioComplexity | - | - | required | Complexity after. |
| `simulations_used` | int | - | ≥ 1 | required | Simulations run, reproduction included. |
| `budget_exhausted` | bool | - | - | required | Whether a wanted simulation was not allowed. |
| `numbers_complete` | bool or null | - | - | required | Whether every number was tried within the budget. Null if not requested. |
| `status` | MinimizationStatus | - | - | required | What may be claimed about the result. |

### SystemVersion

One version of the simulation-only driving software.

| Field | Type | Unit | Constraints | Default | Description |
|---|---|---|---|---|---|
| `schema_version` | 1 | - | - | `1` | Schema version of this file. |
| `name` | string | - | matches `^[a-z][a-z0-9_]{0,63}$` | required | Version name. Not part of the hash. |
| `description` | string | - | length ≤ 500 | `""` | What is special. Not part of the hash. |
| `pipeline` | Pipeline | - | - | required | Implementation used. |
| `gap_method` | GapMethod | - | - | `"bumper_to_bumper"` | How the observed gap is computed. |
| `relative_speed_window_steps` | int | - | ≥ 1, ≤ 100 | `1` | Control steps over which the relative speed is averaged. 1 is no smoothing. |
| `brake_queue_steps` | int | - | ≥ 0, ≤ 100 | `0` | Control steps every brake command waits in a queue. 0 is no queue. |

### RegressionCase

A version-controlled regression test definition. It is complete in itself.

| Field | Type | Unit | Constraints | Default | Description |
|---|---|---|---|---|---|
| `schema_version` | 1 | - | - | `1` | Schema version of this file. |
| `name` | string | - | matches `^[a-z][a-z0-9_]{0,63}$` | required | Name; also the file name. |
| `description` | string | - | length ≤ 500 | `""` | What the case guards. |
| `kind` | RegressionCaseKind | - | - | required | Failure or nominal case. |
| `scenario` | ScenarioConfig | - | - | required | The scenario, controller tuning included. |
| `scenario_hash` | string | - | matches `^[0-9a-f]{64}$` | required | Hash of the scenario, to detect any edit. |
| `seed` | int | - | ≥ 0, ≤ 4294967295 | required | Seed of the run, as in the scenario. |
| `recorded_system` | SystemVersion | - | - | required | Version that showed the recorded behaviour: defective for a failure case. |
| `relevant_requirement_ids` | list of string | - | length ≥ 1 | required | Requirements the case is about: the violated ones for a failure case, all of the scenario's for a nominal case. Every requirement is always judged. |
| `expected_signature` | FailureSignature or null | - | - | required | Failure the recorded version must show. Null for a nominal case. |
| `timing_tolerance_s` | float | s | ≥ 0, ≤ 10 | `0.5` | Accepted shift in time of the failure. |
| `simulator_name` | string | - | length ≥ 1, length ≤ 64 | required | Simulation backend. |
| `simulator_version` | string | - | length ≥ 1, length ≤ 64 | required | Its version. Another one is not comparable. |
| `autotrace_version` | string | - | length ≥ 1, length ≤ 64 | required | Package version that recorded the case. |
| `origin` | RegressionOrigin | - | - | required | Where the case comes from. |

### RegressionOrigin

Where a case comes from.

| Field | Type | Unit | Constraints | Default | Description |
|---|---|---|---|---|---|
| `run_id` | string | - | matches `^[A-Za-z0-9][A-Za-z0-9_-]{0,63}$` | required | Run whose behaviour is recorded in the case. |
| `original_run_id` | string or null | - | - | `null` | The failed run before minimization. Null for nominal cases. |
| `original_scenario_hash` | string or null | - | - | `null` | Scenario before minimization. Null for nominal cases. |
| `minimization_id` | string or null | - | - | `null` | The minimization. Null for nominal cases. |

### RegressionComparison

One case, run with a baseline and a candidate version.

| Field | Type | Unit | Constraints | Default | Description |
|---|---|---|---|---|---|
| `case_name` | string | - | length ≥ 1, length ≤ 64 | required | The case. |
| `case_kind` | RegressionCaseKind | - | - | required | Failure or nominal case. |
| `scenario_hash` | string | - | matches `^[0-9a-f]{64}$` | required | Scenario that both versions ran. |
| `relevant_requirement_ids` | list of string | - | length ≥ 1 | required | Requirements the case is about. |
| `baseline_system` | SystemVersion | - | - | required | Version compared against. |
| `candidate_system` | SystemVersion | - | - | required | Version under test. |
| `baseline` | RunSummary | - | - | required | Run of the baseline. |
| `candidate` | RunSummary | - | - | required | Run of the candidate. |
| `recorded_behaviour_repeated` | bool or null | - | - | required | Whether the baseline showed the recorded failure or pass. Null if the baseline is not the recorded version, so nothing was expected of it. |
| `problems` | list of string | - | - | `[]` | Why the runs cannot be compared, if so. |
| `outcome` | RegressionOutcome | - | - | required | Follows from the two runs. |

### RegressionReport

Structured result of running a regression suite.

| Field | Type | Unit | Constraints | Default | Description |
|---|---|---|---|---|---|
| `schema_version` | 1 | - | - | `1` | Schema version. |
| `report_id` | string | - | matches `^[A-Za-z0-9][A-Za-z0-9_-]{0,63}$` | required | Follows from the cases, versions and software. |
| `created_at_utc` | AwareDatetime | - | - | required | When the suite was started. |
| `simulator_name` | string | - | length ≤ 64 | required | Simulation backend. |
| `simulator_version` | string | - | length ≤ 64 | required | Its version. |
| `autotrace_version` | string | - | length ≤ 64 | required | Package version. |
| `simulations_used` | int | - | ≥ 1 | required | Simulations run. |
| `comparisons` | list of RegressionComparison | - | length ≥ 1 | required | One comparison per case. |

### FeatureConfig

Settings of the feature extraction. Part of the feature specification hash.

| Field | Type | Unit | Constraints | Default | Description |
|---|---|---|---|---|---|
| `schema_version` | 1 | - | - | `1` | Schema version. |
| `safety` | SafetyEvaluationConfig | - | - | `{"schema_version": 1, "name": "eval_v1", "lateral_overlap_margin_m": 0.0, "ttc_min_closing_speed_mps": 0.1, "critical_ttc_s": 1.5, "headway_min_speed_mps": 1.0, "brake_stimulus_deceleration_mps2": 2.0, "brake_response_deceleration_mps2": 0.5}` | Oracle settings whose time-to-collision, headway and critical-TTC definitions the safety-surrogate features reuse. |
| `brake_threshold_mps2` | float | m/s² | > 0, ≤ 12 | `1.0` | A command or measured deceleration at least this strong, as a magnitude, counts as braking. |
| `moving_speed_mps` | float | m/s | ≥ 0, ≤ 10 | `0.5` | The command residual is evaluated only while the ego is at least this fast, because a standing vehicle cannot follow a braking command. |
| `max_lag_s` | float | s | > 0, ≤ 10 | `2.5` | Longest lag searched when estimating the relative-speed lag. |
| `min_lag_pairs` | int | - | ≥ 5, ≤ 1000 | `20` | Fewest aligned sample pairs the lag estimate needs at every lag. |
| `min_rate_std_mps` | float | m/s | ≥ 0, ≤ 10 | `0.2` | The lag is not estimated if the distance rate varies less than this (standard deviation): without dynamics any lag fits. |
| `window_before_s` | float | s | ≥ 0, ≤ 20 | `2.0` | Event window length before the anchor. |
| `window_after_s` | float | s | > 0, ≤ 30 | `6.0` | Event window length after the anchor. |

### FeatureTableManifest

How a stored feature table was produced.

| Field | Type | Unit | Constraints | Default | Description |
|---|---|---|---|---|---|
| `schema_version` | 1 | - | - | `1` | Schema version. |
| `dataset` | string | - | length ≥ 1, length ≤ 64 | required | Dataset the table covers. |
| `feature_set` | FeatureSet | - | - | required | Feature set of the table. |
| `pipeline_version` | string | - | - | required | FEATURE_PIPELINE_VERSION that produced it. |
| `spec_hash` | string | - | - | required | SHA-256 of the pipeline version, the set's feature specifications and the extraction settings. |
| `config` | FeatureConfig | - | - | required | Extraction settings. |
| `feature_names` | list of string | - | - | required | Feature columns, in order. |
| `run_count` | int | - | ≥ 0 | required | Rows of the table. |
| `skipped_run_ids` | list of string | - | - | `[]` | Runs of the dataset without telemetry (failed simulations). |
| `run_ids_hash` | string | - | - | required | SHA-256 of the sorted run identifiers in the table. |
| `content_hash` | string | - | - | required | SHA-256 of the table's values, as CSV text. |
| `software_versions` | map of string to string | - | - | required | autotrace-ai and library versions that produced the table. |

### ClusteringConfig

Parameter candidates and settings for clustering.

| Field | Type | Unit | Constraints | Default | Description |
|---|---|---|---|---|---|
| `schema_version` | 1 | - | - | `1` | Schema version. |
| `pca_components` | list of int | - | length ≥ 1 | `[2, 3, 5, 8]` | PCA dimensions considered during parameter selection. |
| `kmeans_k` | list of int | - | length ≥ 1 | `[2, 3, 4, 5, 6]` | K-Means cluster counts considered during selection. |
| `hdbscan_min_cluster_size` | list of int | - | length ≥ 1 | `[3, 5, 8, 10]` | HDBSCAN minimum cluster sizes considered during selection. |
| `hdbscan_min_samples` | list of int or null | - | length ≥ 1 | `[null, 1, 2, 3]` | HDBSCAN minimum-sample candidates; None uses the default. |
| `stability_repeats` | int | - | ≥ 2, ≤ 100 | `10` | Bootstrap or seed repeats for stability. |
| `random_seed` | int | - | ≥ 0 | `0` | Seed for reproducible selection. |

### ClusteringAssignment

One failed run's clustering assignment.

| Field | Type | Unit | Constraints | Default | Description |
|---|---|---|---|---|---|
| `run_id` | string | - | length ≥ 1 | required | Opaque run identifier. |
| `cluster_id` | int | - | - | required | Cluster identifier; -1 denotes HDBSCAN noise. |
| `noise` | bool | - | - | required | Whether the run is unclassified noise. |
| `pca_coordinates` | list of float | - | length ≥ 2 | required | Position in the PCA space the clustering ran in, largest variance first. |

### ClusteringModelMetadata

How one clustering model was fitted and selected.

| Field | Type | Unit | Constraints | Default | Description |
|---|---|---|---|---|---|
| `schema_version` | 1 | - | - | `1` | Schema version. |
| `dataset` | string | - | length ≥ 1 | required | Dataset that was clustered. |
| `feature_set` | ClusteringFeatureSet | - | - | required | Feature set used. |
| `method` | ClusteringMethod | - | - | required | Clustering algorithm. |
| `config` | ClusteringConfig | - | - | required | Selection settings. |
| `selected_parameters` | map of string to int or float or string or null | - | - | required | Selected PCA and algorithm parameters. |
| `preprocessing_fitted_run_ids` | list of string | - | - | required | Development run identifiers used to fit preprocessing. |
| `fitted_run_ids` | list of string | - | - | required | Run identifiers used to fit the clustering model. |
| `evaluation_run_ids` | list of string | - | - | required | Held-out run identifiers assigned during final evaluation. |
| `explained_variance_ratio` | list of float | - | - | required | PCA explained variance ratios. |
| `software_versions` | map of string to string | - | - | required | Python package versions used for clustering. |

### ClusteringResult

Stored clustering result and model metadata.

| Field | Type | Unit | Constraints | Default | Description |
|---|---|---|---|---|---|
| `schema_version` | 2 | - | - | `2` | Schema version. |
| `metadata` | ClusteringModelMetadata | - | - | required | Model metadata. |
| `assignments` | list of ClusteringAssignment | - | - | required | Assignments of failed runs. |
| `profiles` | list of ClusterProfile | - | - | required | Cluster profiles. |

### ClusterProfile

Summary of one cluster.

| Field | Type | Unit | Constraints | Default | Description |
|---|---|---|---|---|---|
| `cluster_id` | int | - | - | required | Cluster identifier; -1 denotes HDBSCAN noise. |
| `run_count` | int | - | ≥ 0 | required | Runs assigned to the cluster. |
| `noise` | bool | - | - | required | Whether this profile represents unclassified noise. |
| `representative_run_id` | string | - | length ≥ 1 | required | Run nearest the cluster centre in PCA space. |
| `feature_mean` | map of string to float | - | - | required | Mean of each original feature for runs assigned to the cluster. |

### RankedHypothesis

One candidate mechanism of a failed run.

| Field | Type | Unit | Constraints | Default | Description |
|---|---|---|---|---|---|
| `rank` | int | - | ≥ 1 | required | Position in the ranking; 1 is the best candidate. |
| `mechanism` | Mechanism | - | - | required | Candidate failure mechanism. |
| `score` | float | - | ≥ 0, ≤ 1 | required | Score of the method; higher ranks first. Not a calibrated probability. |
| `status` | "hypothesis" | - | - | `"hypothesis"` | Always a hypothesis: a diagnosis is correlational evidence only. |

### Diagnosis

Ranked candidate mechanisms of one failed run.

| Field | Type | Unit | Constraints | Default | Description |
|---|---|---|---|---|---|
| `run_id` | string | - | length ≥ 1 | required | Opaque run identifier. |
| `method` | DiagnosisMethod | - | - | required | Method that ranked the hypotheses. |
| `hypotheses` | list of RankedHypothesis | - | - | required | Every candidate mechanism once, best first. |

### DiagnosisSet

The stored diagnoses of a dataset's failed runs.

| Field | Type | Unit | Constraints | Default | Description |
|---|---|---|---|---|---|
| `schema_version` | 1 | - | - | `1` | Schema version. |
| `dataset` | string | - | length ≥ 1 | required | Dataset whose failed runs were diagnosed. |
| `method` | DiagnosisMethod | - | - | required | Method that ranked the hypotheses. |
| `source_hash` | string | - | length ≥ 1 | required | Hash of the model or of the baseline settings used. |
| `diagnoses` | list of Diagnosis | - | - | required | One diagnosis per failed run. |

### DiagnosisModel

A trained multinomial logistic regression as plain numbers.

| Field | Type | Unit | Constraints | Default | Description |
|---|---|---|---|---|---|
| `schema_version` | 1 | - | - | `1` | Schema version. |
| `dataset` | string | - | length ≥ 1 | required | Dataset the model was trained on. |
| `feature_spec_hash` | string | - | length ≥ 1 | required | Specification hash of the restricted feature set. |
| `feature_names` | list of string | - | length ≥ 1 | required | Input features, in order. |
| `imputation_values` | list of float | - | - | required | Replacement of a missing value, per feature. |
| `indicator_features` | list of string | - | - | required | Features whose absence is an input of its own. |
| `means` | list of float | - | - | required | Mean of each input, indicators last. |
| `scales` | list of float | - | - | required | Scale of each input, indicators last. |
| `mechanisms` | list of Mechanism | - | - | required | Mechanism of each weight row. |
| `weights` | list of list of float | - | - | required | Weight of each standardised input, per mechanism. |
| `intercepts` | list of float | - | - | required | Intercept per mechanism. |
| `regularisation` | float | - | > 0 | required | Selected inverse penalty strength C. |
| `training_run_ids_hash` | string | - | length ≥ 1 | required | Hash of the development run identifiers trained on. |
| `training_run_count` | int | - | ≥ 1 | required | Number of runs trained on. |
| `software_versions` | map of string to string | - | - | required | Package versions used for training. |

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

### TelemetryRow

All recorded signals of one control step.

| Field | Type | Unit | Constraints | Default | Description |
|---|---|---|---|---|---|
| `step_index` | int | - | ≥ 0 | required | Control step number, starting at 0. |
| `time_s` | float | s | ≥ 0, ≤ 300 | required | Simulation time of the sample. |
| `ego_position_m` | float | m | ≥ -1000, ≤ 100000 | required | True ego centre position along the road. |
| `ego_lateral_position_m` | float | m | ≥ -50, ≤ 50 | required | True ego centre offset from the centre of lane 0. |
| `ego_lane_index` | int | - | ≥ 0, ≤ 5 | required | Lane the ego centre is in. |
| `ego_heading_rad` | float | rad | ≥ -3.1416, ≤ 3.1416 | required | True ego heading relative to the road. |
| `ego_speed_mps` | float | m/s | ≥ 0, ≤ 100 | required | True ego speed along the road. |
| `ego_acceleration_mps2` | float | m/s² | ≥ -15, ≤ 15 | required | Actual ego acceleration: change of the true speed over the preceding interval, divided by its length. 0 at step 0 by convention. |
| `target_id` | string or null | - | - | `null` | The ego's target: nearest vehicle ahead in its path. |
| `target_position_m` | float or null | m | ≥ -1000, ≤ 100000 | `null` | True target centre position along the road. |
| `target_lateral_position_m` | float or null | m | ≥ -50, ≤ 50 | `null` | True target centre offset from the centre of lane 0. |
| `target_speed_mps` | float or null | m/s | ≥ 0, ≤ 100 | `null` | True target speed along the road. |
| `target_acceleration_mps2` | float or null | m/s² | ≥ -15, ≤ 15 | `null` | Actual target acceleration, defined like ego_acceleration_mps2. |
| `true_distance_m` | float or null | m | ≥ -50, ≤ 100000 | `null` | True bumper-to-bumper clearance to the target, between the footprints' bounding boxes along the road. Negative if they overlap. |
| `true_relative_velocity_mps` | float or null | m/s | ≥ -100, ≤ 100 | `null` | True target speed minus true ego speed; negative while closing. |
| `ideal_distance_m` | float or null | m | ≥ 0, ≤ 500 | `null` | Gap to the lead as a fault-free sensor reported it, before any fault. |
| `ideal_relative_velocity_mps` | float or null | m/s | ≥ -100, ≤ 100 | `null` | Relative speed of the lead as a fault-free sensor reported it, before any fault. |
| `observed_lead_detected` | bool | - | - | required | Whether the controller's sensor reported a lead. |
| `observed_distance_m` | float or null | m | ≥ 0, ≤ 500 | `null` | Gap to the lead as the controller observed it, after any observation fault. |
| `observed_relative_velocity_mps` | float or null | m/s | ≥ -100, ≤ 100 | `null` | Relative speed of the lead as the controller observed it, after any fault. |
| `requested_acceleration_mps2` | float | m/s² | ≥ -12, ≤ 6 | required | Acceleration the controller requested: its final command after arbitration and limits. Recorded also at the final step, where it was not applied. |
| `applied_acceleration_mps2` | float or null | m/s² | ≥ -12, ≤ 6 | `null` | Command that reached the vehicle, after any actuation fault. |
| `controller_state` | ControllerState or null | - | - | `null` | Controller state after this step's transition. |
| `aeb_active` | bool or null | - | - | `null` | Whether emergency braking was commanded at this step. |
| `collision` | bool | - | - | required | Whether the simulator reports the ego in a collision. Only the final sample of a run can be true. |
| `collision_actor_id` | string or null | - | - | `null` | Collision partner: the vehicle whose footprint is nearest the ego's. |
| `events_started` | list of string | - | - | `[]` | Scripted scenario events that started since the previous sample, as '<actor_id>:<event_type>'. |

### TelemetryTable

The telemetry of one run, sampled at the control rate.

| Field | Type | Unit | Constraints | Default | Description |
|---|---|---|---|---|---|
| `schema_version` | 1 | - | - | `1` | Schema version. |
| `run_id` | string | - | matches `^[A-Za-z0-9][A-Za-z0-9_-]{0,63}$` | required | Run the table belongs to. |
| `scenario_hash` | string | - | matches `^[0-9a-f]{64}$` | required | Hash of the scenario that was run. |
| `sampling_period_s` | float | s | > 0, ≤ 1 | required | Interval between rows: the scenario's control period. Only the last interval of a collision run may be shorter. |
| `physics_time_step_s` | float | s | > 0, ≤ 0.1 | required | Physics integration step of the run. |
| `rows` | list of TelemetryRow | - | length ≥ 1 | required | One row per control step, in time order. |

### MetricValue

One safety metric of one run.

| Field | Type | Unit | Constraints | Default | Description |
|---|---|---|---|---|---|
| `status` | MetricStatus | - | - | required | Whether and how the value can be used. |
| `value` | float or null | - | - | `null` | The metric, in `unit`. Present exactly for valid and lower_bound. |
| `unit` | Unit | - | - | required | SI unit of `value`. |
| `time_s` | float or null | s | ≥ 0, ≤ 300 | `null` | When the value occurred: the sample of a minimum or maximum, or the stimulus of the worst brake response. Null for accumulated metrics. |
| `actor_id` | string or null | - | - | `null` | Other vehicle involved at that time, if any. |
| `note` | string | - | length ≤ 300 | `""` | Why a value is missing, if so. |

### SafetyMetrics

Every deterministic safety metric of one run. Definitions: ``docs/safety_metrics.md``.

| Field | Type | Unit | Constraints | Default | Description |
|---|---|---|---|---|---|
| `collision` | bool | - | - | required | Whether the ego collided. |
| `collision_time_s` | float or null | s | ≥ 0, ≤ 300 | `null` | Time of the collision. Null without one. |
| `collision_actor_id` | string or null | - | - | `null` | Collision partner. Null without a collision. |
| `min_distance` | MetricValue | - | - | required | Minimum bumper-to-bumper clearance to the target, in m. |
| `min_time_to_collision` | MetricValue | - | - | required | Minimum valid time-to-collision to the target, in s. |
| `min_time_headway` | MetricValue | - | - | required | Minimum time headway to the target, in s. |
| `max_brake_response_time` | MetricValue | - | - | required | Longest time from a braking stimulus to the ego's braking response, in s. |
| `max_deceleration` | MetricValue | - | - | required | Largest actual ego deceleration, as a magnitude, in m/s^2. |
| `max_jerk` | MetricValue | - | - | required | Largest magnitude of the ego's actual longitudinal jerk, in m/s^3. |
| `time_below_critical_ttc` | MetricValue | - | - | required | Total time with a valid time-to-collision below the critical value, in s. |

### SafetyMetricResult

Outcome of one safety requirement for one run, computed from true kinematics.

| Field | Type | Unit | Constraints | Default | Description |
|---|---|---|---|---|---|
| `requirement_id` | string | - | matches `^SR-[0-9]{3}$` | required | Requirement that was evaluated. |
| `metric` | SafetyMetric | - | - | required | Metric of the requirement. |
| `status` | RequirementStatus | - | - | required | Satisfied, violated or undetermined. |
| `threshold` | float or null | - | - | `null` | Limit of the requirement, in `unit`. Null for no_collision. |
| `value` | float or null | - | - | `null` | Worst value of the metric over the run, in `unit`. Null if the metric has no value, for example no_collision or not applicable. |
| `unit` | Unit or null | - | - | `null` | SI unit of `value` and `threshold`. |
| `first_violation_time_s` | float or null | s | ≥ 0, ≤ 300 | `null` | Time of the first violation. Null unless violated. |
| `actor_id` | string or null | - | - | `null` | Other vehicle involved at the first violation, if any. |
| `note` | string | - | length ≤ 300 | `""` | Explanation, if needed. |

### SafetyEvaluation

The safety oracle's judgement of one run.

| Field | Type | Unit | Constraints | Default | Description |
|---|---|---|---|---|---|
| `schema_version` | 1 | - | - | `1` | Schema version. |
| `run_id` | string | - | matches `^[A-Za-z0-9][A-Za-z0-9_-]{0,63}$` | required | Run that was judged. |
| `scenario_hash` | string | - | matches `^[0-9a-f]{64}$` | required | Hash of the scenario that was run. |
| `config_name` | string | - | length ≥ 1, length ≤ 32 | required | Oracle settings used. |
| `config_hash` | string | - | matches `^[0-9a-f]{64}$` | required | Hash of the oracle settings used. |
| `verdict` | Verdict | - | - | required | pass, fail or invalid. |
| `invalid_reasons` | list of string | - | - | `[]` | Why the run or its data could not be judged. Empty unless some requirement is undetermined or the data is invalid. |
| `metrics` | SafetyMetrics or null | - | - | `null` | All metrics. Null if the data could not be read at all. |
| `requirement_results` | list of SafetyMetricResult | - | - | `[]` | One result per requirement, sorted by identifier. |
| `first_violation_time_s` | float or null | s | ≥ 0, ≤ 300 | `null` | Earliest violation of any requirement. Null unless the verdict is fail. |

### DatasetConfig

The full, private recipe of a generated dataset.

| Field | Type | Unit | Constraints | Default | Description |
|---|---|---|---|---|---|
| `schema_version` | 1 | - | - | `1` | Schema version. |
| `name` | string | - | matches `^[a-z][a-z0-9_]{0,63}$` | required | Dataset name, unique within a store. |
| `description` | string | - | length ≤ 500 | `""` | Free text. |
| `seed` | int | - | ≥ 0, ≤ 4294967295 | required | Master seed. Every random choice of the dataset comes from generators seeded from it. Keep it private for a held-out benchmark: with the seed and this configuration the fault of every run can be recomputed. |
| `controller` | ControllerParameters | - | - | required | Tuning of the controller under test, embedded in every scenario. |
| `sampling_method` | SamplingMethod | - | - | `"latin_hypercube"` | How base scenarios are drawn. |
| `scenario_types` | list of ScenarioType | - | length ≥ 1 | `["emergency_braking", "cut_in", "stop_and_go"]` | Scenario types to sample. |
| `base_scenarios_per_type` | int | - | ≥ 1, ≤ 1000 | required | Base scenarios drawn per scenario type. |
| `variants_per_base` | int | - | ≥ 1, ≤ 20 | `1` | Variants per base scenario. Variant 0 is the base itself; the others perturb every parameter and use their own seed. |
| `variant_jitter_percent` | int | - | ≥ 0, ≤ 25 | `5` | Largest perturbation of a variant's parameter, in percent of the parameter's range. |
| `faults` | FaultSampling | - | - | `{"fault_types": ["braking_response_delay", "distance_observation_bias", "relative_velocity_observation_delay"], "faults_per_variant": 1, "min_brake_delay_s": 0.2, "max_brake_delay_s": 1.5, "min_bias_magnitude_m": 2.0, "max_bias_magnitude_m": 10.0, "positive_bias_percent": 75, "min_relative_velocity_delay_s": 0.2, "max_relative_velocity_delay_s": 2.0, "max_activation_time_s": 2.0, "restoration_runs": false}` | How faulty runs are drawn. |
| `development_percent` | int | - | ≥ 0, ≤ 100 | `60` | Share of base scenarios for development. |
| `validation_percent` | int | - | ≥ 0, ≤ 100 | `20` | Share of base scenarios for validation. |
| `evaluation_percent` | int | - | ≥ 0, ≤ 100 | `20` | Share of base scenarios held out for the final evaluation. |
| `requirement_set` | RequirementSet or null | - | - | `null` | Requirements every run is judged against; null for each scenario's own. |
| `oracle` | SafetyEvaluationConfig | - | - | `{"schema_version": 1, "name": "eval_v1", "lateral_overlap_margin_m": 0.0, "ttc_min_closing_speed_mps": 0.1, "critical_ttc_s": 1.5, "headway_min_speed_mps": 1.0, "brake_stimulus_deceleration_mps2": 2.0, "brake_response_deceleration_mps2": 0.5}` | Safety oracle settings. |

### FaultSampling

How the faulty runs of each scenario variant are drawn.

| Field | Type | Unit | Constraints | Default | Description |
|---|---|---|---|---|---|
| `fault_types` | list of FaultType | - | length ≥ 1 | `["braking_response_delay", "distance_observation_bias", "relative_velocity_observation_delay"]` | Fault types to inject, without nominal. Each at most once. |
| `faults_per_variant` | int | - | ≥ 1, ≤ 3 | `1` | Faulty runs per variant, each of another type. |
| `min_brake_delay_s` | float | s | > 0, ≤ 2 | `0.2` | Smallest F01 braking response delay. |
| `max_brake_delay_s` | float | s | > 0, ≤ 2 | `1.5` | Largest F01 braking response delay. |
| `min_bias_magnitude_m` | float | m | ≥ 0.1, ≤ 20 | `2.0` | Smallest magnitude of the F02 distance bias. |
| `max_bias_magnitude_m` | float | m | ≥ 0.1, ≤ 20 | `10.0` | Largest magnitude of the F02 distance bias. |
| `positive_bias_percent` | int | - | ≥ 0, ≤ 100 | `75` | Chance, in percent, that an F02 bias is positive (lead looks farther away, the unsafe direction). |
| `min_relative_velocity_delay_s` | float | s | > 0, ≤ 2 | `0.2` | Smallest F03 relative velocity delay. |
| `max_relative_velocity_delay_s` | float | s | > 0, ≤ 2 | `2.0` | Largest F03 relative velocity delay. |
| `max_activation_time_s` | float | s | ≥ 0, ≤ 10 | `2.0` | Latest fault activation time; drawn uniformly from 0 to this. |
| `restoration_runs` | bool | - | - | `false` | Also run each faulty experiment with its faulty component restored to nominal, as a reference for counterfactual validation. |

### DatasetGroundTruth

The private record of a dataset: its recipe and a digest of its results.

| Field | Type | Unit | Constraints | Default | Description |
|---|---|---|---|---|---|
| `schema_version` | 1 | - | - | `1` | Schema version. |
| `config` | DatasetConfig | - | - | required | The recipe. |
| `config_hash` | string | - | matches `^[0-9a-f]{64}$` | required | Hash of the recipe. |
| `planned_runs` | int | - | ≥ 0 | required | Distinct runs in the plan. |
| `completed_runs` | int | - | ≥ 0 | required | Runs executed or re-used so far. |
| `dataset_digest` | string or null | - | - | `null` | SHA-256 over every run's identifier, true-state trace digest and verdict, in run-identifier order. Null until every planned run has been executed. Two generations of one recipe with the same software give the same digest. |

### HiddenSetup

The private recipe of the run under investigation.

| Field | Type | Unit | Constraints | Default | Description |
|---|---|---|---|---|---|
| `schema_version` | 1 | - | - | `1` | Schema version. |
| `scenario` | ScenarioConfig | - | - | required | The public scenario. |
| `faults` | list of FaultConfig | - | length ≥ 1, length ≤ 3 | required | Injected faults, one per component at most. |
| `intervention` | Intervention | - | - | `{"restore_nominal": []}` | Components that were already restored in the original run. |
| `requirement_set` | RequirementSet or null | - | - | `null` | Requirements judged. Null for the scenario's own. |
| `oracle` | SafetyEvaluationConfig | - | - | `{"schema_version": 1, "name": "eval_v1", "lateral_overlap_margin_m": 0.0, "ttc_min_closing_speed_mps": 0.1, "critical_ttc_s": 1.5, "headway_min_speed_mps": 1.0, "brake_stimulus_deceleration_mps2": 2.0, "brake_response_deceleration_mps2": 0.5}` | Settings of the safety oracle. |
| `system` | SystemVersion or null | - | - | `null` | Version of the driving software. Null for the basic pipeline. |

### InvestigationGroundTruth

What was hidden during an investigation: the setup and the true safety metrics.

| Field | Type | Unit | Constraints | Default | Description |
|---|---|---|---|---|---|
| `schema_version` | 1 | - | - | `1` | Schema version. |
| `investigation_id` | string | - | matches `^[A-Za-z0-9][A-Za-z0-9_-]{0,63}$` | required | The investigation. |
| `setup` | HiddenSetup | - | - | required | The private recipe of the original run. |
| `evaluations` | list of SafetyEvaluation | - | length ≥ 1 | required | The oracle's evaluation of the original run and then of every derived run. |

### MinimizationGroundTruth

What was hidden during a minimization: the defect and the true safety metrics.

| Field | Type | Unit | Constraints | Default | Description |
|---|---|---|---|---|---|
| `schema_version` | 1 | - | - | `1` | Schema version. |
| `minimization_id` | string | - | matches `^[A-Za-z0-9][A-Za-z0-9_-]{0,63}$` | required | The minimization. |
| `setup` | HiddenSetup | - | - | required | The private recipe of the original run. Every candidate used its faults, restored components, requirements and oracle settings unchanged. |
| `evaluations` | list of SafetyEvaluation | - | length ≥ 1 | required | The oracle's evaluation of the original run and then of every derived run. |

## Enumerations

### ToolName

Everything the agent can do. There is no other way to act.

Values: `list_failed_runs`, `get_run_details`, `get_telemetry_summary`, `get_safety_metrics`, `get_failure_cluster`, `rank_hypotheses`, `run_counterfactual`, `minimize_scenario`, `get_regression_results`, `generate_investigation_report`

### ToolStatus

What came of a tool call.

Values: `ok`, `unavailable`, `error`, `refused`

### Goal

What the user wants.

Values: `list_failures`, `describe_run`, `rank_hypotheses`, `investigate`, `minimize`, `regression_status`, `out_of_scope`

### RefusalReason

Parts of a request that are never done.

Values: `hidden_labels`, `code_or_shell`, `database_query`, `safety_declaration`, `change_results`, `out_of_scope`

### ClaimKind

What a finding claims.

Values: `observation`, `candidate_hypothesis`, `supported_contributing_factor`, `not_supported`, `inconclusive`

### PolicyKind

Who makes the choices that the graph leaves open.

Values: `deterministic`, `llm`

### InvestigationStatus

State of an agent investigation.

Values: `in_progress`, `completed`, `insufficient_evidence`, `budget_exhausted`, `iteration_limit`, `approval_denied`, `provider_failed`, `refused`

### ScenarioType

Supported driving scenarios.

Values: `emergency_braking`, `cut_in`, `stop_and_go`

### SafetyMetric

Quantities a safety requirement can constrain.

Values: `no_collision`, `min_distance`, `min_time_to_collision`, `min_time_headway`, `max_brake_response_time`, `max_deceleration`, `max_jerk`, `max_time_below_critical_ttc`

### Unit

SI units that a safety threshold or metric value can be expressed in.

Values: `m`, `s`, `m/s^2`, `m/s^3`

### TerminationReason

Why a run ended.

Values: `completed`, `collision`

### ControllerState

Operating state of the ACC/AEB controller.

Values: `free_driving`, `following`, `emergency_braking`, `stopped`

### FailureMode

Kind of requirement violation, listed from most to least severe.

Values: `collision`, `distance_violation`, `time_to_collision_violation`, `time_headway_violation`, `brake_response_violation`, `critical_ttc_exposure_violation`, `deceleration_violation`, `jerk_violation`

### SignatureEventKind

Kinds of event in a failure signature's event pattern.

Values: `scenario_event`, `controller_state`, `aeb_activated`, `aeb_released`, `requirement_violation`, `collision`

### Verdict

Outcome of judging one run against its safety requirements.

Values: `pass`, `fail`, `invalid`

### MetricStatus

Whether a metric could be computed, and how its value is to be read.

Values: `valid`, `lower_bound`, `not_applicable`, `invalid`

### RequirementStatus

Outcome of one requirement.

Values: `satisfied`, `violated`, `undetermined`

### FaultType

Nominal operation and the synthetic fault mechanisms that can be injected.

Values: `nominal`, `braking_response_delay`, `distance_observation_bias`, `relative_velocity_observation_delay`

### Component

Signal paths of the vehicle under test that an intervention can restore.

Values: `brake_actuation`, `distance_sensing`, `relative_speed_sensing`

### SamplingMethod

How base scenarios are drawn from a parameter space.

Values: `latin_hypercube`, `random`

### PartitionName

Partitions of a dataset, assigned per base scenario.

Values: `development`, `validation`, `evaluation`

### ClusteringFeatureSet

Feature set used for clustering.

Values: `restricted`, `assisted`

### ClusteringMethod

Unsupervised clustering algorithm.

Values: `kmeans`, `hdbscan`

### ExecutionStatus

Whether the simulation of a run finished.

Values: `completed`, `simulation_failed`

### FindingStatus

Status of a finding about a candidate failure mechanism.

Values: `hypothesis`, `supported_contributing_factor`, `not_supported`, `inconclusive`

### HypothesisKind

What a hypothesis claims.

Values: `component`, `component_pair`, `scenario_difficulty`

### ExperimentPurpose

Why an investigation runs a simulation.

Values: `reproduction`, `component_repair`, `environment_change`

### EnvironmentChangeKind

Ways to make a scenario easier without touching the vehicle under test.

Values: `larger_initial_gap`, `gentler_braking`

### EvidenceEffect

What happened to the original failure in a counterfactual run.

Values: `failure_removed`, `failure_reduced`, `failure_changed`, `failure_remains`, `no_change`, `unusable`

### Conclusion

Overall outcome of an investigation. None of them claims a sole root cause.

Values: `one_supported_factor`, `multiple_supported_factors`, `joint_factors`, `scenario_difficulty`, `inconclusive`

### InvestigationStrategy

Order in which hypotheses are tested. Both are deterministic.

Values: `rule_guided`, `random`

### InvestigationTermination

Why an investigation stopped.

Values: `all_tested`, `budget_exhausted`, `support_found`, `reproduction_failed`, `too_many_unusable_runs`, `stopped_by_caller`

### MinimizationPhase

Part of the search that made an attempt.

Values: `actors`, `events`, `configuration`, `final_check`, `numbers`

### AttemptOutcome

What happened to a candidate scenario.

Values: `accepted`, `rejected_invalid`, `rejected_failure_changed`, `unresolved`

### MinimizationStatus

What may be claimed about the size of the result. None claims a global minimum.

Values: `one_minimal`, `locally_minimized`, `incomplete_budget`, `not_reproduced`

### Pipeline

Which implementation processes observations and commands.

Values: `basic`, `configurable`

### GapMethod

How the gap to the lead is computed from the two vehicles.

Values: `bumper_to_bumper`, `centre_to_centre`

### RegressionCaseKind

What a case guards.

Values: `failure`, `nominal`

### RegressionOutcome

Result of comparing a candidate version with a baseline version on one case.

Values: `fixed_failure`, `persistent_failure`, `new_regression`, `unchanged_pass`, `invalid_comparison`

### RunRole

Role of a planned run within its scenario variant. Private: it names the faulty run.

Values: `nominal`, `faulty`, `restored`

### PlanStatus

Execution state of a planned run.

Values: `pending`, `completed`, `failed`

### FeatureSet

Which data a feature may be computed from.

Values: `restricted`, `assisted`

### Availability

Where a feature could be computed outside this simulator.

Values: `on_vehicle`, `scripted_scenario`, `simulation_only`
