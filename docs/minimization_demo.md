# Scenario minimization: demonstration

Produced by `uv run python examples/minimization_demo.py`. Every number comes from a simulation made by that script. Faults are synthetic research constructs, and the controller is simulation-only. The rules are in [minimization.md](minimization.md).

| Case | Complexity | Traffic actors | Simulations | Status | Exported file fails the same way |
|---|---:|---:|---:|---|---|
| Irrelevant traffic, distance observation bias of +8 m | 24 to 3 | 9 to 1 | 4 | one_minimal | yes |
| One background vehicle matters, no fault, numbers rounded | 19 to 3 | 8 to 2 | 16 | one_minimal | yes |
| The same with a budget of 5 simulations | 19 to 16 | 8 to 6 | 5 | incomplete_budget | yes |

In the second case the slow background vehicle holds the ego back, so that the other vehicle cuts in close ahead. Without it the run passes, and the search keeps it. Rounding the position of the vehicle that cuts in was refused, because the headway violation would have become a different failure, once even a collision.

## Irrelevant traffic, distance observation bias of +8 m

### Scenario minimization min-fe355f27f678

**1-minimal under the implemented reduction rules: each remaining element was removed on its own, and every time the scenario became invalid or the failure changed. A smaller scenario may still exist.**

- Original run: `original`, scenario `stop_and_go_traffic`, hash `896d88af36e90eaeebaca51f99a48f2703c281962d511651d8dbb558dcbea7f4`, seed 42
- Reproduced bit for bit: yes
- Minimized run: `min-fe355f27f678-r003`, scenario hash `5bf71bed9096cbe70c22734ea73299efa38246556a2a4a5d35689accc25b55a7`
- Failure preserved: yes
- Complexity reduced by 88 %
- Experiments: 4 of at most 100 simulations (the reproduction included) for 5 candidates: 3 accepted, 0 rejected because the failure changed, 2 invalid and never executed, 0 unresolved; 0 answered by an earlier run

| Size | Before | After |
|---|---:|---:|
| Optional actors | 8 | 0 |
| Events | 10 | 2 |
| Configuration elements | 6 | 1 |
| Complexity (sum) | 24 | 3 |
| All traffic actors | 9 | 1 |
| Lanes | 3 | 1 |
| Duration | 35 s | 10.1 s |

#### What had to be preserved

- Failure mode: collision
- Violated requirements, exactly: SR-001, SR-003
- Affected actor: lead
- Triggering event: speed_change of `lead` at 3.00 s
- Delay from there to the violation: 5.55 s; both times within 0.5 s
- Events in between, in order: requirement_violation:SR-003:lead, requirement_violation:SR-001:lead, collision:lead

#### Elements

- Protected: `actor:lead`, `event:lead:speed_change@3.0`
- Unprotected but still present: `event:lead:speed_change@10.0`

#### Attempts

| Attempt | Phase | Elements | Outcome | Run | Why not |
|---|---|---|---|---|---|
| a000 | actors | `actor:bg_l1_0`, `actor:bg_l1_1`, `actor:bg_l1_2`, `actor:bg_l1_3`, `actor:bg_l2_0`, `actor:bg_l2_1`, `actor:bg_l2_2`, `actor:bg_truck`; with it `config:bg_truck.length_m`, `config:bg_truck.max_acceleration_mps2`, `config:bg_truck.width_m`, `event:bg_l1_0:speed_change@7.0`, `event:bg_l1_1:speed_change@6.0`, `event:bg_l1_2:speed_change@5.0`, `event:bg_l1_3:speed_change@4.0`, `event:bg_l2_2:lane_change@5.0`, `event:bg_truck:speed_change@9.0` | accepted | `r001` | - |
| a001 | events | `event:lead:speed_change@10.0`, `event:lead:speed_change@18.0`, `event:lead:speed_change@25.0` | rejected invalid | - | not a valid scenario: stop_and_go needs a vehicle ahead in the ego lane that both slows down and speeds up |
| a002 | events | `event:lead:speed_change@18.0`, `event:lead:speed_change@25.0` | accepted | `r002` | - |
| a003 | configuration | `config:lane_1`, `config:lane_2`, `config:trailing_time` | accepted | `r003` | - |
| a004 | events | `event:lead:speed_change@10.0` | rejected invalid | - | not a valid scenario: stop_and_go needs a vehicle ahead in the ego lane that both slows down and speeds up |

#### Limits

- No global minimum is claimed. The search does not try every subset.
- The result reproduces this failure of this simulation-only controller with the defect of the original run, whatever that is.
- The complexity counts elements without weights and says nothing about how hard the scenario is to drive.

## One background vehicle matters, no fault, numbers rounded

### Scenario minimization min-dfe7e5815777

**1-minimal under the implemented reduction rules: each remaining element was removed on its own, and every time the scenario became invalid or the failure changed. A smaller scenario may still exist.**

- Original run: `original`, scenario `cut_in_dense_traffic`, hash `e1c68750957f57fec11402ed5be31f509554f49c069d25fb30035301a02f3e12`, seed 42
- Reproduced bit for bit: yes
- Minimized run: `min-dfe7e5815777-r014`, scenario hash `6e3178dc08e9daa13475ed7021494df3041413a1b21b21beeda61d35a2884ce2`
- Failure preserved: yes
- Complexity reduced by 84 %
- Experiments: 16 of at most 100 simulations (the reproduction included) for 21 candidates: 7 accepted, 9 rejected because the failure changed, 5 invalid and never executed, 0 unresolved; 1 answered by an earlier run

| Size | Before | After |
|---|---:|---:|
| Optional actors | 7 | 1 |
| Events | 6 | 1 |
| Configuration elements | 6 | 1 |
| Complexity (sum) | 19 | 3 |
| All traffic actors | 8 | 2 |
| Lanes | 3 | 2 |
| Duration | 20 s | 7 s |

#### What had to be preserved

- Failure mode: time_headway_violation
- Violated requirements, exactly: SR-004
- Affected actor: cut_in_vehicle
- Triggering event: lane_change of `cut_in_vehicle` at 5.10 s
- Delay from there to the violation: 0.90 s; both times within 0.5 s
- Events in between, in order: requirement_violation:SR-004:cut_in_vehicle

#### Elements

- Protected: `actor:cut_in_vehicle`, `event:cut_in_vehicle:lane_change@5.1`
- Unprotected but still present: `actor:bg_slow`, `config:lane_1`

#### Attempts

| Attempt | Phase | Elements | Outcome | Run | Why not |
|---|---|---|---|---|---|
| a000 | actors | `actor:bg_l1_far`, `actor:bg_l1_farther`, `actor:bg_l2_0`, `actor:bg_l2_1`, `actor:bg_l2_2`, `actor:bg_truck`, `actor:bg_slow`; with it `config:bg_truck.length_m`, `config:bg_truck.max_acceleration_mps2`, `config:bg_truck.width_m`, `event:bg_l1_far:speed_change@6.0`, `event:bg_l2_0:lane_change@9.0`, `event:bg_l2_0:speed_change@4.0`, `event:bg_slow:speed_change@14.0` | rejected failure changed | `r001` | the verdict is pass |
| a001 | actors | `actor:bg_l2_0`, `actor:bg_l2_1`, `actor:bg_l2_2`, `actor:bg_truck`, `actor:bg_slow`; with it `config:bg_truck.length_m`, `config:bg_truck.max_acceleration_mps2`, `config:bg_truck.width_m`, `event:bg_l2_0:lane_change@9.0`, `event:bg_l2_0:speed_change@4.0`, `event:bg_slow:speed_change@14.0` | rejected failure changed | `r002` | the verdict is pass |
| a002 | actors | `actor:bg_l1_far`, `actor:bg_l1_farther`; with it `event:bg_l1_far:speed_change@6.0` | accepted | `r003` | - |
| a003 | actors | `actor:bg_slow`; with it `event:bg_slow:speed_change@14.0` | rejected failure changed | `r004` | the verdict is pass |
| a004 | actors | `actor:bg_l2_0`, `actor:bg_l2_1`, `actor:bg_l2_2`, `actor:bg_truck`; with it `config:bg_truck.length_m`, `config:bg_truck.max_acceleration_mps2`, `config:bg_truck.width_m`, `event:bg_l2_0:lane_change@9.0`, `event:bg_l2_0:speed_change@4.0` | accepted | `r005` | - |
| a005 | actors | `actor:bg_slow`; with it `event:bg_slow:speed_change@14.0` | rejected failure changed | `r001` (re-used) | the verdict is pass |
| a006 | events | `event:cut_in_vehicle:speed_change@12.0`, `event:bg_slow:speed_change@14.0` | rejected invalid | - | not feasible: 'bg_slow' and 'cut_in_vehicle' are predicted to come within 0.92 m of each other in one lane at 19.4 s (minimum 1 m) |
| a007 | events | `event:bg_slow:speed_change@14.0` | accepted | `r006` | - |
| a008 | events | `event:cut_in_vehicle:speed_change@12.0` | rejected invalid | - | not feasible: 'bg_slow' and 'cut_in_vehicle' are predicted to come within 0.92 m of each other in one lane at 19.4 s (minimum 1 m) |
| a009 | configuration | `config:lane_1`, `config:lane_2`, `config:trailing_time` | rejected invalid | - | not a valid scenario: 'cut_in_vehicle' starts in lane 1, but the road has 1 lane(s) |
| a010 | configuration | `config:lane_2`, `config:trailing_time` | accepted | `r007` | - |
| a011 | actors | `actor:bg_slow` | rejected failure changed | `r008` | the verdict is pass |
| a012 | events | `event:cut_in_vehicle:speed_change@12.0` | accepted | `r009` | - |
| a013 | configuration | `config:lane_1` | rejected invalid | - | not a valid scenario: 'cut_in_vehicle' starts in lane 1, but the road has 1 lane(s) |
| a014 | actors | `actor:bg_slow` | rejected failure changed | `r010` | the verdict is pass |
| a015 | numbers | `actor:cut_in_vehicle` (initial_position_m: 21.4 to 20.0) | rejected failure changed | `r011` | the failure mode is collision instead of time_headway_violation; the set of violated requirements is SR-001, SR-002, SR-004 instead of SR-004; the event sequence is requirement_violation:SR-004:cut_in_vehicle, requirement_violation:SR-002:cut_in_vehicle, requirement_violation:SR-001:cut_in_vehicle, collision:cut_in_vehicle instead of requirement_violation:SR-004:cut_in_vehicle |
| a016 | numbers | `actor:cut_in_vehicle` (initial_position_m: 21.4 to 21.0) | rejected failure changed | `r012` | the failure mode is time_to_collision_violation instead of time_headway_violation; the set of violated requirements is SR-002, SR-004 instead of SR-004; the event sequence is requirement_violation:SR-004:cut_in_vehicle, requirement_violation:SR-002:cut_in_vehicle instead of requirement_violation:SR-004:cut_in_vehicle |
| a017 | numbers | `actor:cut_in_vehicle` (initial_speed_mps: 19.2 to 20.0) | accepted | `r013` | - |
| a018 | numbers | `event:cut_in_vehicle:lane_change@5.1` (start_time_s: 5.1 to 5.0) | accepted | `r014` | - |
| a019 | actors | `actor:bg_slow` | rejected failure changed | `r015` | the verdict is pass |
| a020 | configuration | `config:lane_1` | rejected invalid | - | not a valid scenario: 'cut_in_vehicle' starts in lane 1, but the road has 1 lane(s) |

#### Limits

- No global minimum is claimed. The search does not try every subset.
- The result reproduces this failure of this simulation-only controller with the defect of the original run, whatever that is.
- The complexity counts elements without weights and says nothing about how hard the scenario is to drive.
- Numbers were rounded within fixed bounds, one after the other. They are not claimed to be the simplest possible.

## The same with a budget of 5 simulations

### Scenario minimization min-fb76b58da9f9

**Incomplete: the simulation budget ran out. The scenario preserves the failure, but it may shrink further.**

- Original run: `original`, scenario `cut_in_dense_traffic`, hash `e1c68750957f57fec11402ed5be31f509554f49c069d25fb30035301a02f3e12`, seed 42
- Reproduced bit for bit: yes
- Minimized run: `min-fb76b58da9f9-r003`, scenario hash `8327c9138db4f683de0e62e326f2c2172ad717cbf16e22834a4f6ccec2b2c248`
- Failure preserved: yes
- Complexity reduced by 16 %
- Experiments: 5 of at most 5 simulations (the reproduction included) for 4 candidates: 1 accepted, 3 rejected because the failure changed, 0 invalid and never executed, 0 unresolved; 0 answered by an earlier run

| Size | Before | After |
|---|---:|---:|
| Optional actors | 7 | 5 |
| Events | 6 | 5 |
| Configuration elements | 6 | 6 |
| Complexity (sum) | 19 | 16 |
| All traffic actors | 8 | 6 |
| Lanes | 3 | 3 |
| Duration | 20 s | 20 s |

#### What had to be preserved

- Failure mode: time_headway_violation
- Violated requirements, exactly: SR-004
- Affected actor: cut_in_vehicle
- Triggering event: lane_change of `cut_in_vehicle` at 5.10 s
- Delay from there to the violation: 0.90 s; both times within 0.5 s
- Events in between, in order: requirement_violation:SR-004:cut_in_vehicle

#### Elements

- Protected: `actor:cut_in_vehicle`, `event:cut_in_vehicle:lane_change@5.1`
- Unprotected but still present: `actor:bg_l2_0`, `actor:bg_l2_1`, `actor:bg_l2_2`, `actor:bg_slow`, `actor:bg_truck`, `event:bg_l2_0:speed_change@4.0`, `event:bg_l2_0:lane_change@9.0`, `event:cut_in_vehicle:speed_change@12.0`, `event:bg_slow:speed_change@14.0`, `config:lane_1`, `config:lane_2`, `config:bg_truck.length_m`, `config:bg_truck.width_m`, `config:bg_truck.max_acceleration_mps2`, `config:trailing_time`

#### Attempts

| Attempt | Phase | Elements | Outcome | Run | Why not |
|---|---|---|---|---|---|
| a000 | actors | `actor:bg_l1_far`, `actor:bg_l1_farther`, `actor:bg_l2_0`, `actor:bg_l2_1`, `actor:bg_l2_2`, `actor:bg_truck`, `actor:bg_slow`; with it `config:bg_truck.length_m`, `config:bg_truck.max_acceleration_mps2`, `config:bg_truck.width_m`, `event:bg_l1_far:speed_change@6.0`, `event:bg_l2_0:lane_change@9.0`, `event:bg_l2_0:speed_change@4.0`, `event:bg_slow:speed_change@14.0` | rejected failure changed | `r001` | the verdict is pass |
| a001 | actors | `actor:bg_l2_0`, `actor:bg_l2_1`, `actor:bg_l2_2`, `actor:bg_truck`, `actor:bg_slow`; with it `config:bg_truck.length_m`, `config:bg_truck.max_acceleration_mps2`, `config:bg_truck.width_m`, `event:bg_l2_0:lane_change@9.0`, `event:bg_l2_0:speed_change@4.0`, `event:bg_slow:speed_change@14.0` | rejected failure changed | `r002` | the verdict is pass |
| a002 | actors | `actor:bg_l1_far`, `actor:bg_l1_farther`; with it `event:bg_l1_far:speed_change@6.0` | accepted | `r003` | - |
| a003 | actors | `actor:bg_slow`; with it `event:bg_slow:speed_change@14.0` | rejected failure changed | `r004` | the verdict is pass |

#### Limits

- No global minimum is claimed. The search does not try every subset.
- The result reproduces this failure of this simulation-only controller with the defect of the original run, whatever that is.
- The complexity counts elements without weights and says nothing about how hard the scenario is to drive.
