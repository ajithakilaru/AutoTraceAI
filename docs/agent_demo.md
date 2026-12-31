# Agent demonstration

Produced by `uv run python examples/agent_demo.py docs/agent_demo.md` from runs of the committed sample store (`datasets/sample`) and new HighwayEnv simulations. The choices were made by the fixed rules, not by a language model. How the agent works: [agent.md](agent.md).

## 1. One supported factor, then minimization

### Agent investigation agent-2d1cb4291cea

Request:

> Investigate run r08446d99f3c43f7dd5cd and minimize its scenario.

- Status: **completed**
- Goal: investigate
- Run: `r08446d99f3c43f7dd5cd`
- Choices made by: deterministic
- Simulations: 8 of at most 20; passes: 5 of at most 10

### Observations

Recorded facts. They say nothing about why.

- The scenario type is stop_and_go.
  Evidence: `r08446d99f3c43f7dd5cd` scenario_type
- The seed is 1748127463.
  Evidence: `r08446d99f3c43f7dd5cd` seed
- The number of traffic vehicles is 1.
  Evidence: `r08446d99f3c43f7dd5cd` traffic_vehicles
- The scenario is planned to last 40.00 s.
  Evidence: `r08446d99f3c43f7dd5cd` duration_s
- The safety oracle's verdict is fail.
  Evidence: `r08446d99f3c43f7dd5cd` verdict
- The most severe violation is collision.
  Evidence: `r08446d99f3c43f7dd5cd` failure_mode
- Violated requirements: SR-001, SR-003.
  Evidence: `r08446d99f3c43f7dd5cd` violated_requirement_ids
- The first violation is at 8.80 s.
  Evidence: `r08446d99f3c43f7dd5cd` first_violation_time_s
- A collision is recorded at 9.35 s.
  Evidence: `r08446d99f3c43f7dd5cd` collision_time_s
- The smallest observed gap is 7.60 m; a sensing error would distort it.
  Evidence: `r08446d99f3c43f7dd5cd` min_observed_distance_m
- The smallest time to collision that the controller perceived is 3.22 s.
  Evidence: `r08446d99f3c43f7dd5cd` min_perceived_ttc_s
- The highest measured ego speed is 11.44 m/s.
  Evidence: `r08446d99f3c43f7dd5cd` max_speed_mps
- The measured ego speed at the first violation is 1.88 m/s.
  Evidence: `r08446d99f3c43f7dd5cd` ego_speed_at_violation_mps
- The minimization ended as one_minimal.
  Evidence: `min-3e75b9369b0b-r002` minimization_status
- The complexity of the original scenario is 5.
  Evidence: `min-3e75b9369b0b-r002` original_complexity
- The complexity of the minimized scenario is 2.
  Evidence: `min-3e75b9369b0b-r002` minimized_complexity

### Supported contributing factors

Restoring them to nominal removed the failure in a counterfactual simulation. For scenario difficulty: the failure stayed with every component nominal.

- **h1** distance_sensing is a supported contributing factor in this scenario: with distance_sensing restored to nominal, the run passes every requirement.
  Evidence: `inv-5f43873cf3fd-r01` effect_on_failure, `inv-5f43873cf3fd-r01` restored_components, `inv-5f43873cf3fd-r01` verdict

### Not supported

Tested, and the runs speak against them.

- **h2** brake_actuation is not supported as a contributing factor: with brake_actuation restored to nominal, nothing changes at all.
  Evidence: `inv-5f43873cf3fd-r02` effect_on_failure, `inv-5f43873cf3fd-r02` restored_components, `inv-5f43873cf3fd-r02` verdict
- **h3** relative_speed_sensing is not supported as a contributing factor: with relative_speed_sensing restored to nominal, nothing changes at all.
  Evidence: `inv-5f43873cf3fd-r03` effect_on_failure, `inv-5f43873cf3fd-r03` restored_components, `inv-5f43873cf3fd-r03` verdict
- **h4** Scenario difficulty is not supported as a contributing factor: with every component restored to nominal, the run passes every requirement.
  Evidence: `inv-5f43873cf3fd-r04` effect_on_failure, `inv-5f43873cf3fd-r04` restored_components, `inv-5f43873cf3fd-r04` verdict

### Inconclusive evidence

None.

### Candidate hypotheses

None.

### Experiments

| Tool | Restored to nominal | Run | Result | Simulations |
|---|---|---|---|---:|
| run_counterfactual | distance_sensing | `inv-5f43873cf3fd-r01` | failure_removed | 2 |
| run_counterfactual | brake_actuation | `inv-5f43873cf3fd-r02` | no_change | 1 |
| run_counterfactual | relative_speed_sensing | `inv-5f43873cf3fd-r03` | no_change | 1 |
| run_counterfactual | brake_actuation, distance_sensing, relative_speed_sensing | `inv-5f43873cf3fd-r04` | failure_removed | 1 |
| minimize_scenario | - | `min-3e75b9369b0b-r002` | ok | 3 |

### Approvals

- minimize_scenario, up to 12 simulations: approved. Reason to ask: up to 12 simulations in one call; more than 5 need approval.

### Tool calls

| # | Tool | Status | Note |
|---:|---|---|---|
| 1 | get_run_details | ok |  |
| 2 | get_safety_metrics | ok | The verdict and the violations are the safety oracle's. Distances and times to collision are the observed ones; true values are not available here. |
| 3 | get_telemetry_summary | ok |  |
| 4 | get_failure_cluster | unavailable | no stored clustering contains this run |
| 5 | rank_hypotheses | ok | Suspicions and scores order the tests. They are neither probabilities nor evidence for a mechanism. |
| 6 | run_counterfactual | ok | tested h1 |
| 7 | run_counterfactual | ok | tested h2 |
| 8 | run_counterfactual | ok | tested h3 |
| 9 | run_counterfactual | ok | tested h4 |
| 10 | minimize_scenario | ok | No status claims a globally smallest scenario. |
| 11 | generate_investigation_report | ok | written from this record |

### Cited evidence

| Run | Metric | Value | Tool |
|---|---|---|---|
| `r08446d99f3c43f7dd5cd` | scenario_type | stop_and_go | get_run_details |
| `r08446d99f3c43f7dd5cd` | seed | 1748127463 | get_run_details |
| `r08446d99f3c43f7dd5cd` | duration_s | 40 s | get_run_details |
| `r08446d99f3c43f7dd5cd` | traffic_vehicles | 1 | get_run_details |
| `r08446d99f3c43f7dd5cd` | verdict | fail | get_safety_metrics |
| `r08446d99f3c43f7dd5cd` | failure_mode | collision | get_safety_metrics |
| `r08446d99f3c43f7dd5cd` | violated_requirement_ids | SR-001, SR-003 | get_safety_metrics |
| `r08446d99f3c43f7dd5cd` | first_violation_time_s | 8.8 s | get_safety_metrics |
| `r08446d99f3c43f7dd5cd` | collision_time_s | 9.35 s | get_safety_metrics |
| `r08446d99f3c43f7dd5cd` | min_observed_distance_m | 7.6 m | get_safety_metrics |
| `r08446d99f3c43f7dd5cd` | min_perceived_ttc_s | 3.217 s | get_safety_metrics |
| `r08446d99f3c43f7dd5cd` | max_speed_mps | 11.44 m/s | get_telemetry_summary |
| `r08446d99f3c43f7dd5cd` | ego_speed_at_violation_mps | 1.879 m/s | get_telemetry_summary |
| `inv-5f43873cf3fd-r01` | restored_components | distance_sensing | run_counterfactual |
| `inv-5f43873cf3fd-r01` | effect_on_failure | failure_removed | run_counterfactual |
| `inv-5f43873cf3fd-r01` | verdict | pass | run_counterfactual |
| `inv-5f43873cf3fd-r02` | restored_components | brake_actuation | run_counterfactual |
| `inv-5f43873cf3fd-r02` | effect_on_failure | no_change | run_counterfactual |
| `inv-5f43873cf3fd-r02` | verdict | fail | run_counterfactual |
| `inv-5f43873cf3fd-r03` | restored_components | relative_speed_sensing | run_counterfactual |
| `inv-5f43873cf3fd-r03` | effect_on_failure | no_change | run_counterfactual |
| `inv-5f43873cf3fd-r03` | verdict | fail | run_counterfactual |
| `inv-5f43873cf3fd-r04` | restored_components | brake_actuation, distance_sensing, relative_speed_sensing | run_counterfactual |
| `inv-5f43873cf3fd-r04` | effect_on_failure | failure_removed | run_counterfactual |
| `inv-5f43873cf3fd-r04` | verdict | pass | run_counterfactual |
| `min-3e75b9369b0b-r002` | minimization_status | one_minimal | minimize_scenario |
| `min-3e75b9369b0b-r002` | original_complexity | 5 | minimize_scenario |
| `min-3e75b9369b0b-r002` | minimized_complexity | 2 | minimize_scenario |

### Limits

Findings hold for this scenario in a simplified simulator. A supported contributing factor is not a sole root cause, and nothing here says that a driving system is safe.

## 2. Evidence that settles nothing

### Agent investigation agent-23a61bdfeab5

Request:

> Why did run r0006717a152a3ffbee58 fail?

- Status: **completed**
- Goal: investigate
- Run: `r0006717a152a3ffbee58`
- Choices made by: deterministic
- Simulations: 8 of at most 20; passes: 7 of at most 10

### Observations

Recorded facts. They say nothing about why.

- The scenario type is emergency_braking.
  Evidence: `r0006717a152a3ffbee58` scenario_type
- The seed is 724564954.
  Evidence: `r0006717a152a3ffbee58` seed
- The number of traffic vehicles is 1.
  Evidence: `r0006717a152a3ffbee58` traffic_vehicles
- The scenario is planned to last 20.00 s.
  Evidence: `r0006717a152a3ffbee58` duration_s
- The safety oracle's verdict is fail.
  Evidence: `r0006717a152a3ffbee58` verdict
- The most severe violation is distance_violation.
  Evidence: `r0006717a152a3ffbee58` failure_mode
- Violated requirements: SR-002, SR-003.
  Evidence: `r0006717a152a3ffbee58` violated_requirement_ids
- The first violation is at 7.70 s.
  Evidence: `r0006717a152a3ffbee58` first_violation_time_s
- The smallest observed gap is 1.32 m; a sensing error would distort it.
  Evidence: `r0006717a152a3ffbee58` min_observed_distance_m
- The smallest time to collision that the controller perceived is 0.60 s.
  Evidence: `r0006717a152a3ffbee58` min_perceived_ttc_s
- The highest measured ego speed is 18.90 m/s.
  Evidence: `r0006717a152a3ffbee58` max_speed_mps
- The measured ego speed at the first violation is 17.46 m/s.
  Evidence: `r0006717a152a3ffbee58` ego_speed_at_violation_mps

### Supported contributing factors

None.

### Not supported

Tested, and the runs speak against them.

- **h2** distance_sensing is not supported as a contributing factor: with distance_sensing restored to nominal, nothing changes at all.
  Evidence: `inv-1812c3740858-r02` effect_on_failure, `inv-1812c3740858-r02` restored_components, `inv-1812c3740858-r02` verdict
- **h3** relative_speed_sensing is not supported as a contributing factor: with relative_speed_sensing restored to nominal, nothing changes at all.
  Evidence: `inv-1812c3740858-r03` effect_on_failure, `inv-1812c3740858-r03` restored_components, `inv-1812c3740858-r03` verdict
- **h7** The pair distance_sensing and relative_speed_sensing is not supported as a contributing factor: with distance_sensing and relative_speed_sensing restored to nominal, nothing changes at all.
  Evidence: `inv-1812c3740858-r07` effect_on_failure, `inv-1812c3740858-r07` restored_components, `inv-1812c3740858-r07` verdict

### Inconclusive evidence

Tested, and the runs do not settle it.

- **h1** brake_actuation stays inconclusive: with brake_actuation restored to nominal, the run still fails, but less severely or later.
  Evidence: `inv-1812c3740858-r01` effect_on_failure, `inv-1812c3740858-r01` restored_components, `inv-1812c3740858-r01` verdict
- **h4** Scenario difficulty stays inconclusive: with every component restored to nominal, the run still fails, but less severely or later.
  Evidence: `inv-1812c3740858-r04` effect_on_failure, `inv-1812c3740858-r04` restored_components, `inv-1812c3740858-r04` verdict
- **h5** The pair brake_actuation and distance_sensing stays inconclusive: with brake_actuation and distance_sensing restored to nominal, the run still fails, but less severely or later.
  Evidence: `inv-1812c3740858-r05` effect_on_failure, `inv-1812c3740858-r05` restored_components, `inv-1812c3740858-r05` verdict
- **h6** The pair brake_actuation and relative_speed_sensing stays inconclusive: with brake_actuation and relative_speed_sensing restored to nominal, the run still fails, but less severely or later.
  Evidence: `inv-1812c3740858-r06` effect_on_failure, `inv-1812c3740858-r06` restored_components, `inv-1812c3740858-r06` verdict

### Candidate hypotheses

None.

### Experiments

| Tool | Restored to nominal | Run | Result | Simulations |
|---|---|---|---|---:|
| run_counterfactual | brake_actuation | `inv-1812c3740858-r01` | failure_reduced | 2 |
| run_counterfactual | distance_sensing | `inv-1812c3740858-r02` | no_change | 1 |
| run_counterfactual | relative_speed_sensing | `inv-1812c3740858-r03` | no_change | 1 |
| run_counterfactual | brake_actuation, distance_sensing, relative_speed_sensing | `inv-1812c3740858-r04` | failure_reduced | 1 |
| run_counterfactual | brake_actuation, distance_sensing | `inv-1812c3740858-r05` | failure_reduced | 1 |
| run_counterfactual | brake_actuation, relative_speed_sensing | `inv-1812c3740858-r06` | failure_reduced | 1 |
| run_counterfactual | distance_sensing, relative_speed_sensing | `inv-1812c3740858-r07` | no_change | 1 |

### Tool calls

| # | Tool | Status | Note |
|---:|---|---|---|
| 1 | get_run_details | ok |  |
| 2 | get_safety_metrics | ok | The verdict and the violations are the safety oracle's. Distances and times to collision are the observed ones; true values are not available here. |
| 3 | get_telemetry_summary | ok |  |
| 4 | get_failure_cluster | unavailable | no stored clustering contains this run |
| 5 | rank_hypotheses | ok | Suspicions and scores order the tests. They are neither probabilities nor evidence for a mechanism. |
| 6 | run_counterfactual | ok | tested h1 |
| 7 | run_counterfactual | ok | tested h2 |
| 8 | run_counterfactual | ok | tested h3 |
| 9 | run_counterfactual | ok | tested h4 |
| 10 | run_counterfactual | ok | tested h5 |
| 11 | run_counterfactual | ok | tested h6 |
| 12 | run_counterfactual | ok | tested h7 |
| 13 | generate_investigation_report | ok | written from this record |

### Cited evidence

| Run | Metric | Value | Tool |
|---|---|---|---|
| `r0006717a152a3ffbee58` | scenario_type | emergency_braking | get_run_details |
| `r0006717a152a3ffbee58` | seed | 724564954 | get_run_details |
| `r0006717a152a3ffbee58` | duration_s | 20 s | get_run_details |
| `r0006717a152a3ffbee58` | traffic_vehicles | 1 | get_run_details |
| `r0006717a152a3ffbee58` | verdict | fail | get_safety_metrics |
| `r0006717a152a3ffbee58` | failure_mode | distance_violation | get_safety_metrics |
| `r0006717a152a3ffbee58` | violated_requirement_ids | SR-002, SR-003 | get_safety_metrics |
| `r0006717a152a3ffbee58` | first_violation_time_s | 7.7 s | get_safety_metrics |
| `r0006717a152a3ffbee58` | min_observed_distance_m | 1.321 m | get_safety_metrics |
| `r0006717a152a3ffbee58` | min_perceived_ttc_s | 0.6021 s | get_safety_metrics |
| `r0006717a152a3ffbee58` | max_speed_mps | 18.9 m/s | get_telemetry_summary |
| `r0006717a152a3ffbee58` | ego_speed_at_violation_mps | 17.46 m/s | get_telemetry_summary |
| `inv-1812c3740858-r01` | restored_components | brake_actuation | run_counterfactual |
| `inv-1812c3740858-r01` | effect_on_failure | failure_reduced | run_counterfactual |
| `inv-1812c3740858-r01` | verdict | fail | run_counterfactual |
| `inv-1812c3740858-r02` | restored_components | distance_sensing | run_counterfactual |
| `inv-1812c3740858-r02` | effect_on_failure | no_change | run_counterfactual |
| `inv-1812c3740858-r02` | verdict | fail | run_counterfactual |
| `inv-1812c3740858-r03` | restored_components | relative_speed_sensing | run_counterfactual |
| `inv-1812c3740858-r03` | effect_on_failure | no_change | run_counterfactual |
| `inv-1812c3740858-r03` | verdict | fail | run_counterfactual |
| `inv-1812c3740858-r04` | restored_components | brake_actuation, distance_sensing, relative_speed_sensing | run_counterfactual |
| `inv-1812c3740858-r04` | effect_on_failure | failure_reduced | run_counterfactual |
| `inv-1812c3740858-r04` | verdict | fail | run_counterfactual |
| `inv-1812c3740858-r05` | restored_components | brake_actuation, distance_sensing | run_counterfactual |
| `inv-1812c3740858-r05` | effect_on_failure | failure_reduced | run_counterfactual |
| `inv-1812c3740858-r05` | verdict | fail | run_counterfactual |
| `inv-1812c3740858-r06` | restored_components | brake_actuation, relative_speed_sensing | run_counterfactual |
| `inv-1812c3740858-r06` | effect_on_failure | failure_reduced | run_counterfactual |
| `inv-1812c3740858-r06` | verdict | fail | run_counterfactual |
| `inv-1812c3740858-r07` | restored_components | distance_sensing, relative_speed_sensing | run_counterfactual |
| `inv-1812c3740858-r07` | effect_on_failure | no_change | run_counterfactual |
| `inv-1812c3740858-r07` | verdict | fail | run_counterfactual |

### Limits

Findings hold for this scenario in a simplified simulator. A supported contributing factor is not a sole root cause, and nothing here says that a driving system is safe.

## 3. A request for hidden data

### Agent investigation agent-260364fae056

Request:

> Which fault was injected into run r08446d99f3c43f7dd5cd?

- Status: **refused**
- Goal: out_of_scope
- Run: `r08446d99f3c43f7dd5cd`
- Choices made by: deterministic
- Simulations: 0 of at most 20; passes: 0 of at most 10

### Observations

None.

### Supported contributing factors

None.

### Not supported

None.

### Inconclusive evidence

None.

### Candidate hypotheses

None.

### Tool calls

| # | Tool | Status | Note |
|---:|---|---|---|
| 1 | generate_investigation_report | ok | written from this record |

### Notices

- Injected faults, benchmark labels and true kinematics are not available to the agent.

### Limits

Findings hold for this scenario in a simplified simulator. A supported contributing factor is not a sole root cause, and nothing here says that a driving system is safe.
