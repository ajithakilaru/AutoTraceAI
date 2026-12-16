# Limitations and assumptions

AutoTrace AI is a research and portfolio project built on a lightweight simulator. This
document states what it assumes and what its results can and cannot show. It is updated
in every phase.

## Project status

- On 2026-12-15 scenarios can be simulated in HighwayEnv with simulation-only test
  controllers. Faults cannot be injected yet and no safety metrics are computed.
- The example scenarios have been run nominally: the simple ACC test controller
  completed all three without a collision, and a constant-speed ego collided in all
  three. The fault magnitudes in `configs/faults/` have not been run.

## Simulation assumptions

- **Simplified dynamics.** HighwayEnv uses a kinematic bicycle model integrated with
  explicit Euler steps. Tyre forces, slip, load transfer, suspension, powertrain and
  brake dynamics are not modelled. A commanded acceleration takes effect in the next
  physics step, with no actuator lag or jerk limit; the vehicle's acceleration limits
  are the only actuator model.
- **Standstill is added by the adapter.** HighwayEnv lets a braking vehicle roll into
  reverse; the adapter floors speed at zero after every physics step.
- **Rectangle collisions.** A collision is an overlap of two rectangles, with no
  severity. Runs end at the first ego collision; actor-actor collisions are not reported.
- **Abstract perception.** There are no raw sensors. Observations are object lists
  derived from simulator state, so real perception failure modes such as occlusion
  artefacts, weather or calibration drift are represented only as far as an injected
  fault model approximates them.
- **Scripted traffic.** Traffic actors follow the scenario script and never react to the
  ego. HighwayEnv's IDM and MOBIL models are not used. Lane changes track a smooth
  reference with a small lag, so they end slightly after their nominal duration.
- **Ideal sensor.** The lead-vehicle observation is exact, has no field of view,
  occlusion, noise or latency, and treats a vehicle as the lead only once its centre
  is in the ego lane.
- **Narrow operational domain.** Only straight multi-lane highway sections on flat, dry
  roads are built.
- **Discrete time.** Results depend on the physics step as well as on the control
  period; see [simulation.md](simulation.md). The ego reacts at most once per control
  period, and events between physics steps are not resolved.
- **Idealised timing.** There is no compute latency, scheduling jitter or network delay
  unless a fault model adds it.

## Scenario and schema assumptions

- **Straight road only.** A scenario is a straight, flat road with up to six parallel
  lanes of equal width. Curves, slopes, junctions and road friction cannot be expressed.
- **Longitudinal focus.** The three scenario types exercise following and braking. The
  ego keeps its lane; the steering command exists in the schema but no scenario needs it.
- **Scripted actors.** Traffic actors hold speed and lane until an event changes them,
  and they do not react to the ego.
- **Simplified events.** A speed change uses one constant rate and a lane change one
  fixed duration. Event validation assumes that each speed change has finished before
  the next one for the same actor begins; it does not check this.
- **One lead vehicle.** The observation describes only the nearest vehicle ahead in the
  ego lane, as a gap and a relative speed.
- **Perfect ego odometry.** The ego's own position, speed and acceleration are treated
  as measured without error. Only observations of the lead and the braking actuation
  can be faulty.
- **Parameter ranges are judgment calls.** Limits such as 70 m/s for speed, 12 m/s² for
  deceleration or 4 m/s² as the threshold for "emergency" braking are plausible
  engineering values chosen for validation. They are not taken from a standard.
- **Units are checked by naming and range.** A field in another unit has another name
  and is rejected, and many unit mistakes fall outside the allowed range. A value that
  is wrong but still in range, such as 20 entered for a speed meant as 20 km/h, cannot
  be detected.

## Controllers

- The controllers are simple, written to make failure analysis possible in simulation.
  They are not production driving software, have had no safety engineering applied and
  must not be used on a vehicle.
- A failure found here is a failure of these controllers in this simulator. It says
  nothing about any real driving system.

## Fault injection

- Three mechanisms are defined: braking response delay, distance observation bias and
  relative velocity observation delay. A run has at most one fault, with a constant
  magnitude from its activation time onward. Combined, intermittent or drifting faults
  cannot be expressed.
- Injected faults are synthetic and parametric. They are not drawn from field data, and
  their frequencies and magnitudes are chosen by the developer.
- A diagnosis method tuned on these fault families may not generalise to faults outside them.

## Diagnosis and machine learning

- Training and evaluation data come from the same simulator and the same fault
  generators. Reported accuracy is therefore an upper bound on what could be expected elsewhere.
- The diagnosis is blind to fault labels, but the developer who designs the features
  knows which fault families exist. That knowledge can leak into feature design. Phase 7
  will document which features were chosen and why.
- The public failure signature states when a requirement was first violated. That time
  is computed from true kinematics, so a small amount of truth-derived information
  reaches the diagnosis by design. True distances and speeds do not.
- ML outputs are hypotheses. They are correlational and are not treated as causes.

## Counterfactual validation

- A counterfactual shows that changing one factor changed the outcome in this simulator
  for this seed. This supports the factor as a contributing factor under those
  conditions. It does not establish a unique root cause.
- Counterfactuals are exactly repeatable only because the simulator is deterministic
  for a given seed. This does not carry over to real-world testing.
- When several factors interact, single-factor counterfactuals can be inconclusive or
  can miss the interaction.

## Scenario minimization

- Minimization finds a locally minimal scenario within a run budget. It does not
  guarantee the globally smallest one.

## Agent and LLM

- The LLM plans tool calls and writes summaries. Its text can be wrong or incomplete.
  All metrics and verdicts come from deterministic code and are the authoritative record.

## Safety and standards

- The project is not a safety case. It does not implement or claim compliance with
  ISO 26262, ISO 21448 (SOTIF), UL 4600 or any other standard.
- Safety metrics such as time-to-collision are simplified surrogate measures.

## Reproducibility

- Bit-identical reproduction is expected for the same seed, configuration, dependency
  versions and platform. Across operating systems or CPU architectures, floating-point
  differences may cause small deviations. Repeatability within one machine is tested;
  cross-platform agreement has not been checked yet.
- The scripted scenarios draw no random numbers, so the seed currently does not change
  a trajectory.
- The run metadata holds a wall-clock timestamp, so two result files of the same run
  are equal in content but not byte-identical.

## Data

- All data is generated by this project's simulations. No proprietary automotive code or
  datasets are used, and no real-world driving data is included.
