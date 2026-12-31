# Simulation backend

AutoTrace runs scenarios in [HighwayEnv](https://github.com/Farama-Foundation/HighwayEnv)
through the adapter `autotrace_ai.simulation.highway_env_backend.HighwayEnvBackend`,
which implements the `SimulationBackend` interface. This page describes what the
adapter does, how time is stepped, what the simulator models and what it does not,
and how to reproduce the demonstration.

Verified against highway-env 1.12.2, gymnasium 1.4.0, pygame-ce 2.5.8 and Python 3.11
on 2026-12-15 (Windows 10). The full test suite, including the rendering tests, also
passed on Linux (GitHub Actions `ubuntu-latest`, no display) on 2026-12-16.

## Components

| Component | Module | Role |
|---|---|---|
| `HighwayEnvBackend` | `simulation.highway_env_backend` | Builds the scenario in HighwayEnv, steps it, reports `WorldState`. |
| `IdealLeadObservationProcessor` | `simulation.observation` | Fault-free lead-vehicle sensor computed from true state. |
| `AccAebController` | `control.controller` | The ACC/AEB controller under test, see [controllers.md](controllers.md). Simulation-only. |
| `ConstantAccelerationController` | `simulation.controllers` | Open-loop test controller for kinematic checks and provoking collisions. |
| `run_scenario` | `simulation.runner` | Closed loop of backend, sensor, optional fault injector and controller; returns telemetry, true-state trace and signal trace. |
| `plot_run`, `plot_pair` | `simulation.plots` | PNG telemetry plot of one run, or of a nominal and a faulty run, evaluated from ground truth. |
| Scenario builders, feasibility | `scenarios` | Build the three scenario types with optional background traffic; check feasibility. See [below](#scenario-builders-and-feasibility). |
| `SyntheticFaultInjector`, `run_pair` | `faults` | Fault injection and paired runs, see [faults.md](faults.md). |
| `autotrace-ai simulate`, `compare`, `evaluate` | `cli` | Command line front end. |

`simulate` and `compare` report observations only. Safety metrics and the PASS / FAIL /
INVALID verdict come from `autotrace-ai evaluate`, which runs the deterministic oracle on
the run's true kinematics; see [safety_metrics.md](safety_metrics.md).

## Physics rate and control rate

Two rates are involved, and they are deliberately different.

| | Physics (simulation) | Control (policy) |
|---|---|---|
| Set by | `simulation.time_step_s` | `simulation.control_period_s` |
| HighwayEnv name | `simulation_frequency` = 1 / time step | `policy_frequency` = 1 / control period |
| Example scenarios | 0.05 s, 20 Hz | 0.1 s, 10 Hz |
| What happens | Every vehicle's kinematic model is integrated one explicit Euler step; collisions are checked; scripted actors update their own commands. | The ego controller receives one observation and returns one command. |

One call to `HighwayEnvBackend.step(action)` advances one control period, which is
`control_period_s / time_step_s` physics steps (2 in the examples). The ego command is
applied at the first physics step and held for the rest of the period (zero-order hold).
The schema guarantees that the control period is a whole multiple of the time step.

Consequences:

- Results depend on the physics step as well as on the controller. The same commands at
  the same control rate give slightly different positions at 20 Hz and at 100 Hz physics,
  because explicit Euler integration error depends on the step
  (`test_physics_rate_changes_the_result_even_at_the_same_control_rate`).
- The ego reacts at most once per control period. Scripted actors change behaviour at
  physics resolution, so an event at 5.00 s takes effect at 5.00 s even if the ego only
  sees it at its next control step.
- When the ego collides, the control step ends at that physics step. The final state of a
  collision run can therefore lie between two control instants.

HighwayEnv's own loop derives the number of physics steps per control step by floor
division of two floating-point frequencies, which can be off by one for rates such as
1 / 0.03 Hz. The adapter replaces that loop and counts physics steps from the validated
schema values instead.

## Coordinates and units

HighwayEnv works in metres, seconds and radians, so no unit conversion is needed.

- The road starts at x = 0 and runs along +x. Positions are vehicle centres.
- Lane `i` has its centre at y = `i * lane_width_m`. Lane 0 is the rightmost lane and +y
  points left, matching the schemas.
- Rendered images draw +y downwards, so lane 0 appears at the **top** of the picture.
- Speed is reported as the velocity component along the road, `speed * cos(heading)`.
- Acceleration is the change of that speed over the last control period, read from the
  simulator. It is therefore the acceleration that actually happened, including
  saturation and the zero-speed floor, not the command. It is 0 in the initial state.

## Ground truth comes from vehicle state, not rewards

Every `WorldState` field is read from HighwayEnv's vehicle objects: `position`,
`heading`, `speed`, `lane_index` and `crashed`. The adapter's environment returns a
reward of 0 and computes no HighwayEnv observation; neither carries safety information
in AutoTrace. Collision status is HighwayEnv's `crashed` flag for the ego, which it sets
when the ego's rectangle intersects another vehicle's rectangle.

## Changes to HighwayEnv's default behaviour

All changes are made in the adapter module; HighwayEnv itself is not modified.

| Change | Reason |
|---|---|
| Speed is floored at zero after each physics step. | HighwayEnv's kinematic model has no standstill: a braking vehicle integrates into reverse (verified: −1.5 m/s after braking past zero). |
| Length, width and maximum speed come from each `VehicleConfig`. | HighwayEnv defaults to 5 m × 2 m and caps every vehicle at 40 m/s. |
| The vehicle step uses `simulation.portable_math` instead of numpy's trigonometry. | The last digit of `sin`, `cos` and their relatives depends on the operating system and the processor (ADR-042). A contract test compares the step with HighwayEnv's own. |
| Traffic actors follow the scenario events, not IDM/MOBIL. | Scenarios must be scripted and repeatable. |
| The physics loop counts steps from the schema and stops at the ego collision. | See above. |
| `step` computes no HighwayEnv observation and no reward. | Unused; the pandas-based `Kinematics` observation took about 95 % of run time. |
| Ego commands go through HighwayEnv's `ContinuousAction` with the ranges set to the ego's limits. | Commands beyond the vehicle's acceleration, deceleration or steering limits saturate at the limit. |
| Vehicles get display colours: ego green, actors blue, crashed vehicles red. | Readability of rendered images only. |

### Scripted actors

- **Speed change**: from the event's start time the actor accelerates or brakes at the
  event's rate until it reaches the target speed exactly. If a later speed event starts
  before an earlier one finishes, the later one takes over.
- **Lane change**: the actor follows a smooth (raised-cosine) lateral reference from its
  lane centre to the target lane centre over `duration_s`, tracked by a heading
  controller that steers HighwayEnv's bicycle model. The time constants are HighwayEnv's
  own lateral defaults (0.6 s lateral, 0.2 s heading). Because the vehicle tracks the
  reference with a small lag, the actual manoeuvre ends slightly after `duration_s`;
  the tests allow 1.5 s for it to settle within 5 cm.
- Actors never react to the ego.

## Scenario builders and feasibility

`autotrace_ai.scenarios` builds scenarios in code. It is public and blind: it imports
no ground truth and no fault.

| Builder | Main parameters (defaults reproduce the example file) |
|---|---|
| `emergency_braking(parameters, ...)` | ego and lead speed (30 m/s), initial gap (55 m), braking start (5 s), lead deceleration (8 m/s²), final lead speed (0) |
| `cut_in(parameters, ...)` | ego speed (25 m/s), cut-in speed (22 m/s), longitudinal gap (40 m), lane change start and duration (4 s, 3 s), optional slow-down (to 18 m/s from 8 s) |
| `stop_and_go(parameters, ...)` | ego and lead speed (10 m/s), gap (20 m), stop-and-go cycles (stop at 3 s and 18 s, resume at 10 s and 25 s), braking and acceleration rates |

Every builder takes the controller tuning (for example `v1_clean`), the set speed,
lane count, duration, seed and name. It returns a validated scenario and refuses an
infeasible one. With default arguments each builder returns exactly the scenario in
`configs/scenarios/`, same hash included (tested). Actor behaviour is scheduled
explicitly as speed and lane change events; no actor reacts to the ego.

### Background traffic

A traffic actor with `background: true` is optional traffic:

- It can have its own scheduled events.
- The scenario-type rules (a hard-braking lead, a vehicle cutting in, a lead that stops
  and goes) ignore it.
- `ScenarioConfig.without_background()` removes it with its events and always leaves a
  valid scenario of the same type. Scenario minimization (Phase 10) relies on this.

Helpers:

- `background_traffic(...)` creates evenly spaced vehicles at one speed per lane. With
  a speed spread, each lane's speed is drawn from a generator seeded by the caller.
- `with_background(scenario, actors, events)` adds them to a scenario.

Example files: `emergency_braking_traffic.json` and `cut_in_traffic.json`. In both, the
traffic stays out of the ego lane, and the ego's true trajectory is bit-identical with
and without it (tested).

### Feasibility

Schema validation checks values and static consistency. `check_feasibility(scenario)`
also looks at what the scripted traffic will do. It predicts every actor's motion with
the backend's own rule (latest started speed event, explicit Euler at `time_step_s`,
speed floored at zero) and reports:

- a vehicle that starts partly before the start of the road;
- a traffic actor that starts in the ego lane behind the ego. The controller does not
  observe rearward, and scripted actors do not react;
- a lane change while the actor is slower than 0.5 m/s, the slowest speed at which the
  backend steers a scripted actor (a test ties the two constants together);
- two scripted actors that come closer than 1 m (bumper to bumper) in a shared lane. A
  lane-changing actor occupies both lanes.

Builders, `run_experiment`, `run_pair` and `autotrace-ai compare` refuse an infeasible
scenario with `ScenarioFeasibilityError`. `simulate` still runs any valid scenario.

How well the prediction matches the simulator (tested against the backend):

- straight motion: exact;
- during a lane change: within 0.12 m and 0.08 m/s, because the vehicle's heading slows
  its motion along the road; the 1 m margin covers this.

The ego is not predicted: its motion depends on the controller under test, and an ego
collision is a test outcome, not an infeasible scenario. Rules that would need the ego's
future position, such as an actor changing into the ego lane behind the ego, are not
checked.

## Simplified dynamics and sensing

The results are only as good as this model. In particular:

- **Kinematic bicycle model.** Speed changes instantly by the commanded acceleration;
  there are no tyre forces, slip, load transfer, suspension, powertrain or brake
  dynamics. Acceleration limits are the only actuator model.
- **No actuator lag or jerk limit.** A braking command acts in the next physics step.
- **Flat, dry, straight road.** Friction does not limit braking; the deceleration limit
  in `VehicleConfig` stands in for it.
- **Rectangle collisions.** A collision is any overlap of two rectangles. There is no
  collision severity. After a collision HighwayEnv pushes the vehicles apart and brakes
  them; AutoTrace ends the run at the collision, so that behaviour is never recorded.
  Collisions between two traffic actors are possible and are not reported as ego
  collisions.
- **Ideal sensing.** `IdealLeadObservationProcessor` reports the nearest vehicle ahead
  whose centre is in the ego lane, with exact gap and relative speed, up to 150 m.
  There is no field of view, occlusion, noise, latency, missed or false detection. A
  cutting-in vehicle becomes the lead only when its centre crosses the lane line.
- **Perfect ego odometry.** Ego position, speed and acceleration are exact.

## Determinism and seeds

- `reset` seeds HighwayEnv with the scenario seed (`env.reset(seed=...)`), which seeds the
  generator HighwayEnv passes to the road.
- Scripted scenarios draw no random numbers, so today the seed does not change the
  trajectory. A test documents this; it will fail, as intended, once a stochastic
  element is added.
- Identical scenario, controller and dependency versions give identical states,
  including on repeated runs in one process and with rendering on or off.
- HighwayEnv draws one random action inside its own `reset` to fill its info
  dictionary. AutoTrace never uses that action.
- Randomly sampled actions are used in exactly one place: the installation smoke test
  `tests/integration/test_highway_install.py`, which runs the stock `highway-v0` environment.

### Trace digest and golden runs

- `RunOutcome.trace_digest` is the SHA-256 of the whole true-state trace (run identifier
  excluded). Floats are serialised in their exact shortest round-trip form, so two runs
  have the same digest only if every recorded value is bit-identical. `autotrace-ai
  simulate` prints it as `trace digest`, so results from two machines can be compared by
  one line.
- `tests/golden/simulation_runs.json` stores the digest, the per-step digests and the
  outcome of six reference runs: each example scenario with the ACC/AEB controller and with
  the constant-speed controller. `tests/regression/test_golden_runs.py` reruns them and requires
  bit-identical results. On a mismatch it reports the first differing control step and
  the platform and package versions on both sides.
- CI runs the golden test on Linux and on Windows against the same file. A passing CI run
  therefore means both platforms produce bit-identical trajectories for these runs, with
  the locked dependency versions. Other CPU architectures (for example ARM) and other
  dependency versions are not checked.
- The golden file changes only on purpose, like the golden scenario hashes. After a
  reviewed, intended change in behaviour, regenerate it and say so in the commit:

  ```bash
  uv run python -m tests.golden_runs
  ```

## Headless execution and rendering

- `HighwayEnvBackend()` (no render mode) is headless: it never initialises a display
  (`test_headless_run_never_initialises_a_display`).
- `HighwayEnvBackend(render_mode="rgb_array")` allows `render()`, which returns an
  800 × 200 × 3 `uint8` image of the scene centred on the ego. Drawing is offscreen; no
  window opens. Rendering does not change the simulation.
- pygame needs a video driver even offscreen. The platform default is tried first. If
  none is configured and the default fails, as on a Linux machine without a display,
  SDL's `offscreen` driver is tried. `SDL_VIDEODRIVER=dummy` is refused, because
  HighwayEnv disables drawing under it and would return blank images.
- Verified on Windows 10 with a desktop session and on Linux CI without a display. The
  rendering tests have no skip path, so a missing video driver fails CI. Each CI run also
  renders `cut_in` to a GIF and uploads it as the artifact `demo-<os>`.

## Failure handling

The backend never substitutes data. If HighwayEnv raises, returns a non-finite value or a
state outside the schema, `SimulationError` is raised with the original exception as its
cause. Stepping before `reset` or after the run has ended also raises. The CLI then exits
with code 1 and prints no summary.

## Upgrading HighwayEnv

The adapter subclasses `AbstractEnv` and `Vehicle`, overrides private methods such as
`_simulate` and `_reset`, and reads vehicle attributes (ADR-014). HighwayEnv does not
promise to keep these stable, so a new release can break the adapter or, worse, change
results silently. Three safeguards:

1. `pyproject.toml` pins `highway-env>=1.12.2,<1.13`, and `uv.lock` pins the exact
   version. A test fails if the upper bound is removed.
2. `tests/integration/test_highway_env_contract.py` checks, by name, every HighwayEnv internal the
   adapter relies on: overridden method signatures, configuration keys, the
   `ContinuousAction` options, constructor parameters, the attributes read and set,
   that per-vehicle `MAX_SPEED` takes effect and that the `color` attribute is drawn.
3. `tests/regression/test_golden_runs.py` detects any change in simulated behaviour.

To upgrade:

```bash
# 1. Raise the pin in pyproject.toml, for example to <1.14, then:
uv lock --upgrade-package highway-env
uv sync
# 2. The contract test names any internal that changed; adapt highway_env_backend.py.
uv run pytest tests/integration/test_highway_env_contract.py
# 3. The golden test shows whether results changed, and from which step.
uv run pytest tests/regression/test_golden_runs.py
# 4. Only if the change is understood and accepted: regenerate and record it.
uv run python -m tests.golden_runs
uv run pytest
```

Then update the version line at the top of this page and the table of changes above,
and record the upgrade and any change in results in `docs/decisions.md`.

## Reproducing the demonstration

From the repository root, on Windows PowerShell or a POSIX shell:

```bash
uv sync

# Headless runs with the ACC/AEB controller (v1_clean tuning)
uv run autotrace-ai simulate configs/scenarios/emergency_braking.json
uv run autotrace-ai simulate configs/scenarios/cut_in.json
uv run autotrace-ai simulate configs/scenarios/stop_and_go.json

# Open-loop constant speed: ignores the braking lead and collides
uv run autotrace-ai simulate configs/scenarios/emergency_braking.json --controller constant

# Optional rendering: animated GIF of the cut-in, every 2nd control step
uv run autotrace-ai simulate configs/scenarios/cut_in.json --gif data/demo/cut_in.gif --gif-every 2

# Minimal Python example
uv run python examples/simulation_smoke.py

# Nominal and faulty run of one scenario, same seed (see faults.md)
uv run autotrace-ai compare configs/scenarios/stop_and_go.json --fault configs/faults/distance_observation_bias.json
uv run python examples/paired_fault_run.py
```

The scenario file can also be given as `--scenario FILE` instead of positionally.

Results recorded on 2026-12-17 (Windows 10, highway-env 1.12.2, seed 42). They describe
these simulation-only controllers in this simulator, and nothing else. Controller
behaviour, AEB activation and telemetry plots are in [controllers.md](controllers.md#results-with-v1_clean).

| Scenario | Controller | Termination | Final ego position, speed |
|---|---|---|---|
| emergency_braking | acc_aeb (v1_clean) | completed at 20.00 s | 239.39 m, 0.00 m/s |
| cut_in | acc_aeb (v1_clean) | completed at 20.00 s | 409.97 m, 17.86 m/s |
| stop_and_go | acc_aeb (v1_clean) | completed at 35.00 s | 181.15 m, 9.56 m/s |
| emergency_braking | constant (0 m/s²) | collision at 8.75 s | 272.25 m, 30.00 m/s |

The GIF has 101 frames, 800 × 200 pixels. `data/` is git-ignored, so it is not committed.
The exact trace digests of these runs are in `tests/golden/simulation_runs.json`; for
example `cut_in` with the ACC/AEB controller has
`4c0e8e74bd557bb8d2b1594f436670f46ad1f07f7a5396ecf2f5791ff4d9fb2d`.
