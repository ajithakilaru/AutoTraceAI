# Limitations and assumptions

AutoTrace AI is a research and portfolio project built on a lightweight simulator. This
document states what it assumes and what its results can and cannot show. It is updated
in every phase.

## Project status

- On 2026-12-17 the following work:
  - scenarios can be built;
  - they can be simulated in HighwayEnv with the simulation-only ACC/AEB controller;
  - runs can be made in nominal and fault-injected pairs;
  - runs can be judged PASS, FAIL or INVALID by the deterministic safety oracle;
  - runs can be stored, and synthetic datasets of paired runs can be generated,
    resumed, validated and summarised (Phase 7).

- On 2026-12-21 interpretable features can also be extracted from stored runs, in a
  restricted set (controller-accessible signals) and a simulator-assisted set, and the
  1,998-run `large_v1` dataset has been analysed (Phase 8, part A). Since
  2026-12-30 failed runs can be diagnosed with ranked hypotheses (Phase 8, part B).
- The three original example scenarios complete nominally with the v1_clean tuning; a
  constant-speed ego collides in all three. Every sample fault configuration has been run.
  Collisions occur with F01 1.5 s, F02 +8 m and F03 2.0 s in specific scenarios. One
  scenario, `cut_in_close`, collides without any fault. The outcomes and the faults that
  did not behave as expected are in [faults.md](faults.md#observed-behaviour).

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
  fixed duration. Schema validation assumes that each speed change has finished before
  the next one for the same actor begins; it does not check this. The feasibility check
  predicts the actual speed profile, including overlapping speed changes.
- **Feasibility is checked for traffic, not for the ego.** `check_feasibility` predicts
  scripted actors only. A scenario in which the ego is bound to collide is feasible:
  that is a test outcome. An actor changing into the ego lane behind the ego is not
  detected. `simulate` runs scenarios without the feasibility check.
- **Background traffic is non-reactive.** Background actors follow their schedule and
  do not react to the ego or to each other; the feasibility check only makes sure they
  do not collide with each other as scripted.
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
- The ACC/AEB controller was developed independently from textbook control laws and
  makes no claim to satisfy ISO 26262, ISO 15622, ISO 22839, UN R152 or any other
  standard. Its thresholds (v1_clean) were chosen in simulation, on the three example
  scenarios with the ideal sensor; they are not validated for other conditions.
- It is longitudinal only, reacts to one lead, has a constant set speed and no driver
  interaction, and uses an unfiltered lead-acceleration estimate that passes perception
  errors through. Details: [controllers.md](controllers.md#assumptions-and-limits).
- Nominal success in three scenarios is not evidence of safety. The tuning was chosen
  so that the nominal runs are clean, which makes them a baseline for fault injection,
  not a validation result.

## Fault injection

- **Research constructs.** The faults are synthetic. Three mechanisms (F01 braking
  response delay, F02 distance observation bias, F03 relative velocity observation
  delay) act on one signal path each. They are parametric, not drawn from field data,
  and their magnitudes are chosen by the developer.
- **One constant fault per run.** A run has at most one fault, with a constant severity
  from its activation on. Combined, intermittent, drifting or noise-like faults cannot be
  expressed, and neither can faults of the ego's odometry or of lead detection.
- **Definitions are choices.** F01 delays only the brake part of the command, and F03
  restarts its buffer when the lead is lost. Other definitions would give other results
  (see ADR-023 and [faults.md](faults.md)).
- **Delay resolution.** Delays are resolved at the control period (0.1 s); a delay that
  is not a multiple rounds up.
- **Shared perception.** ACC and AEB read the same perceived observation, so an
  observation fault defeats both. With F02 +8 m in stop-and-go the ego collides without
  the AEB triggering.
- **Fault does not mean failure, and failure does not mean fault.** Some active faults
  make a run safer (negative F02 bias). F01 with 0.3 to 1.0 s enlarges the smallest gap
  in stop-and-go. A scenario can fail with no fault (`cut_in_close`).
- **Verdicts ignore the fault.** Since Phase 6 the oracle judges every run from true
  kinematics against its requirements. Whether a fault was injected plays no part:
  measured results are in [safety_metrics.md](safety_metrics.md#measured-results).
- **Narrow generalisation.** A diagnosis method tuned on these fault families may not
  generalise to faults outside them.

## Safety evaluation

Definitions are in [safety_metrics.md](safety_metrics.md).

- **Thresholds are research assumptions.** The settings of `eval_v1` (critical TTC
  1.5 s, closing-speed floor 0.1 m/s, headway speed floor 1 m/s, brake stimulus 2 m/s²,
  brake response 0.5 m/s²) and the requirement thresholds were chosen by the developer
  for this simulator. They are not from a standard and not validated for any vehicle.
  Other values change which runs pass.
- **Surrogate measures.** TTC assumes constant speeds and ignores accelerations. Time
  headway, clearance and exposure time are surrogates for risk, not measures of harm.
  Collisions have no severity.
- **Box geometry.** Footprints are axis-aligned bounding boxes of the rotated vehicle
  rectangles, which are conservative by up to about 0.6 m during a lane change. Only a
  straight road is supported.
- **Oracle target and sensor lead differ.** The oracle uses footprint overlap; the
  sensor uses the lane of the vehicle's centre. The oracle can therefore see a cut-in
  conflict before the controller can. This is intended, but it should be kept in mind
  when reading brake response times.
- **Brake response is one definition.** It is measured from a true stimulus (the target
  braking at 2 m/s² or more, or a new closing target) to the ego's actual deceleration
  reaching 0.5 m/s². A run that ends first gives a lower bound.
- **Jerk includes artefacts.** The arrival at standstill, where the adapter's speed floor
  ends braking within one step, and the AEB step both produce large jerk values
  (45–80 m/s³ in emergency braking). No sample requirement limits jerk.
- **Time resolution.** Metrics are evaluated at the control period (0.1 s), with a
  shorter last interval in collision runs. Extremes between samples are missed.
- **Only the ego is judged.** Conflicts between other actors are not evaluated.
- **The oracle package loads the fault schema module.** The safety and telemetry modules
  import nothing from `faults` or `ground_truth.faults`, which the static boundary test
  enforces. However, importing any `ground_truth` submodule runs the package's
  `__init__`, which re-exports the fault label models. So `ground_truth.faults` is
  loaded, but never read, when the oracle is imported. The runtime boundary test
  therefore checks only that the fault injection package `faults` is not loaded.

## Experiment store and datasets

Details in [datasets.md](datasets.md).

- **Sampling ranges are choices.** The parameter ranges and constraints of each
  scenario type are the developer's choices. They are not drawn from naturalistic
  driving data or from a standard, and they decide how often runs fail: in `initial_v1`,
  7 of 36 nominal runs fail (6 of them cut-ins), so some sampled scenarios are beyond the
  simulation-only controller without any fault.
- **Latin hypercube stratification is approximate.** A rejected point is replaced by a
  constrained random draw, so the strata are exact only when nothing is rejected. The
  number of rejections is reported. With few base scenarios per type the coverage of
  an 8-dimensional space is thin.
- **Seeds hardly vary the scenarios.** The scripted scenarios draw no random numbers,
  so the scenario seed does not change a trajectory. Variants differ by their jittered
  parameters; their seeds matter only once background traffic is sampled.
- **Recipes with seeds are public.** The dataset seed fixes the plan, including which
  run carries which fault. The committed recipes contain their seeds, so their
  "held-out" partition is reproducible but not secret. For a real held-out benchmark,
  keep the recipe (or at least its seed) out of the repository; the seed is never
  written to the public half of a store.
- **The paired design is visible.** Runs that share a scenario hash form a group with
  exactly one nominal run. A blind method could exploit this structure, for example by
  comparing runs within a group. Phase 8 must either state that it uses the grouping or
  hide it from the method.
- **Public intervention is withheld.** Generated restoration runs record an empty
  intervention publicly, because their restored component names the fault. A blind
  reader sees them as runs identical to their nominal partner.
- **One oracle per store.** A store keeps one oracle setting and one requirement set.
  Judging the same runs differently needs another store.
- **Runtime and storage estimates are linear.** They extrapolate 108 runs on one
  Windows machine in one process. Catalog growth, other hardware and other scenario
  mixes are not measured.
- **No parallel execution.** Runs execute one at a time.
- **Partitions are per dataset.** A base scenario drawn by two datasets (which needs
  the same point) can sit in different partitions of each.
- **The sample dataset is binary data in git.** `datasets/sample` (2.3 MB) must be
  regenerated deliberately when simulated behaviour or the run keys change; a test
  fails until it is.

## Counterfactual investigation

- A supported factor is one whose repair removes *this* failure in *this* scenario. It is
  not proof of a sole root cause, and nothing is claimed about other scenarios.
- Only three components can be repaired, and a repair makes a component ideal. A mechanism
  outside them shows up as scenario difficulty or as inconclusive.
- The verdict is binary. A repair that lifts a metric just over its threshold counts as
  removing the failure. The true margins are in the operator's table, not in the evidence.
- The simulator is deterministic, so one run per intervention is enough here. With a
  stochastic simulator the rule would need repeated runs.
- The scripted scenarios draw no random numbers and traffic does not react to the ego.
  Preserving the seed and the traffic script is therefore exact, but it has not been
  exercised with random or reactive traffic.
- A remaining failure counts as reduced if it comes at least 0.5 s later. This value, and
  the thresholds of the telemetry indicators, are research assumptions. The indicators were
  chosen with the fault families in mind; they affect only the order of the tests.
- A constant distance bias is visible in telemetry only when the run ends in a collision.
- Pairs are tested only on request, and only if no single repair removes the failure. An
  interaction of all three components is reported as inconclusive.
- An investigation can name a component as soon as its repair changes the run. This is what
  an intervention is for, but it is stronger access than a passive diagnosis has, so its
  findings must not be compared with the accuracy of the classifier.

- The strategy benchmark ([strategy_benchmark.md](strategy_benchmark.md)) compares orders of
  only four single tests in one simulator. Its learned strategy does not transfer to unseen
  scenario types, and its test set `strategy_test_v1` has been scored once.
- The default order tests the scenario itself last. In that benchmark this was worse than
  random order when stopping at the first supported finding.

## Diagnosis and machine learning

- Training and evaluation data come from the same simulator and the same fault
  generators. Expect lower accuracy elsewhere.
- The supervised diagnosis learns from development labels, so it recognises only the
  three injected fault families. A new kind of malfunction is still assigned to one of the
  four mechanisms; there is no "unknown" answer. Its scores are not calibrated
  probabilities.
- The diagnosis is scored against the *injected* fault, which need not have caused the
  failure: many scenarios fail without a fault too. The report therefore also scores the
  runs whose scenario passes without the fault. That subset is small.
- The label-free baseline uses features that were chosen with the fault families in mind.
  Its suspicion level (0.9) is a research assumption, fixed before any scoring.
- The evaluation partition of `large_v1` has now been scored for the diagnosis. A later
  model that is changed in response to those scores needs fresh held-out data.
- The diagnosis is blind to fault labels, but the developer who designs the features
  knows which fault families exist. That knowledge leaks into feature design: several
  restricted features (the relative-speed lag, the brake command residual and the
  distance-rate residual) were chosen because each fault mechanism should disturb them.
  Every feature and its rationale is listed in [feature_catalog.md](feature_catalog.md).
  A diagnosis that uses them is blind to labels, not to the designer's knowledge of the
  fault families.
- Ideal actuation: HighwayEnv applies the commanded acceleration directly, so in runs
  without a braking delay the measured acceleration equals the previous command up to
  floating-point rounding. A braking delay is therefore perfectly separable on
  `large_v1` (univariate development AUC 1.000). On a vehicle, actuator lag and noise
  would make it much harder to see.
- Clean signals: apart from the injected faults there is no sensor noise, dropout or
  latency, so the residual features are near zero in nominal runs.
- Noisy labels near the threshold: all 69 nominal emergency-braking failures in
  `large_v1` have a minimum TTC between 1.375 and 1.499 s, just under the 1.5 s
  requirement, which equals the controller's AEB trigger. PASS and FAIL there are
  nearly arbitrary.
- Undiagnosable failures: in 72 `large_v1` cut-in runs (24 variants, all three runs of
  each) the sensor never detects the vehicle that collides with the ego. No
  controller-accessible feature can explain those failures.
- Scenario type predicts the fault for stop-and-go: stop-and-go runs fail only with a
  distance bias, so a model can learn the fault from the scenario type alone. 63% of
  nominal cut-in runs fail, so cut-in failures say little about faults.
- The observation carries no lead identifier. A lead change in a cut-in looks like a
  jump in the measured distance, and the distance-rate residuals cannot tell the two
  apart.
- The event windows are anchored on the scripted event time of the scenario, which a
  vehicle on the road would not know. The catalog marks the event-aligned features as
  available on a proving ground only, for this reason.

## Unsupervised failure clustering

- The clustering benchmark is not a diagnosis or a causal attribution. Cluster
  appearance is compared with hidden fault labels only after fitting and parameter
  selection, and the result does not promote a cluster to a supported contributing
  factor.
- K-Means is fitted on development failures and predicts validation and held-out
  evaluation failures. scikit-learn HDBSCAN is transductive: its held-out evaluation
  rows are clustered together with development and validation rows. Its assignments
  are therefore held-out clustering results, not predictive assignments to unseen rows.
- HDBSCAN noise is an unclassified result. It is reported separately and is not treated
  as an incorrect prediction.
- The benchmark reports weak or overlapping clusters honestly. Low silhouette,
  low stability and high noise are not converted to a mechanism label.
- Scenario-family agreement is compared with fault-label agreement. A stronger
  scenario score shows that scenario families are a source of separation; it does not
  establish that the scenario caused the failure or that a fault was absent.
- The benchmark currently uses the same simulator, fault generators and scenario
  families as feature extraction. Its results are not evidence of generalisation to
  another vehicle, sensor stack or real-world fault distribution.

## Optional telemetry autoencoder

- The optional autoencoder is a 1D convolutional representation learner, not a
  diagnosed failure mechanism. Its latent clusters are descriptive and do not establish
  causality.
- The weights are fitted on development rows. Validation rows only decide when training
  stops. Held-out evaluation rows are used for neither.
- The report covers three training seeds. It does not cover other dataset seeds,
  partitions, latent sizes or network layouts.
- A run that ends early is padded with zeros after its last sample, so the latent vector
  can also reflect how long the run lasted.
- The default sequence is 81 event-aligned control steps at 0.1 s, with six channels.
  Missing or padded samples are masked from reconstruction loss.
- Restricted sequences use controller-accessible telemetry. Assisted sequences use
  true kinematics plus the requested command, so they are simulation-only.
- The autoencoder is unsupervised. It may preserve scenario-family structure rather
  than fault mechanisms; the actual benchmark report compares it with engineered
  features without claiming a universal improvement.
- CPU inference timing and model size are measured on the development machine and are
  not a performance guarantee on other hardware.
- The univariate AUCs and correlations in [features.md](features.md) are descriptive
  statistics on the development partition, not results of a trained model.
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

- Minimization finds a scenario that is 1-minimal under the implemented reduction rules, if
  the budget suffices. It does not guarantee the globally smallest one: elements that can only
  go together may be missed.
- Protected elements and the scenario-type rules can keep an element that the failure does not
  need, such as the drive-off after a collision in `stop_and_go`.
- "The same failure" is defined by the public failure signature and a timing tolerance of
  0.5 s, a project-specific research assumption. It does not show that the mechanism behind the
  failure is the same.
- The complexity measure counts elements without weights.
- Scripted traffic does not react to other vehicles. With reactive traffic, removing one actor
  could change the behaviour of others, and the search would need more simulations.

## Regression tests

- The suite holds three failure cases and six nominal ones, all scripted, in one simulator with
  one controller tuning. Passing it says nothing about other situations and is not a safety
  validation.
- The defects are synthetic and were put in on purpose. The corrected version removes them by
  configuration of the same code, so the suite does not show how well a correction written
  without knowing the defect would do.
- The corrected version behaves like the reference in the compared scenarios. It still fails
  the scenarios that are too demanding for the controller.
- A case is valid for one simulator version. After an upgrade the cases must be reviewed and
  exported again.

## Agent and LLM

- The LLM plans tool calls and words findings. Its text can be wrong or incomplete.
  All metrics and verdicts come from deterministic code and are the authoritative record.
- Findings are checked for references, numbers, statuses and some words, not for meaning. A
  sentence that words a cited verdict wrongly can pass.
- Without a language model, requests are read by keywords. The rules met 1 of 15 loosely worded
  evaluation questions.
- No language model has been evaluated. The mocked models in the tests show that the limits
  hold, not that a real model investigates well.
- The questions and the rules have the same author, so the score of the rules on the first
  question set is optimistic.
- The approval limits (5 simulations per call, 10 in total) are project-specific choices.
- With a language model, the request and public metrics leave the machine.

## Dashboard

- It serves one user on one machine and has no login. It listens on 127.0.0.1 only.
- A started experiment cannot be cancelled. The list of active experiments and the conversation
  are lost when the server stops; finished results are kept.
- The pages were checked in Chrome on Windows only. The automated tests cover the content of
  the pages, not their layout.
- The Ground-truth Evaluation page is separated by code and a switch, not by access rights.
  Whoever runs the dashboard can read the hidden labels.

## Safety and standards

- The project is not a safety case. It does not implement or claim compliance with
  ISO 26262, ISO 21448 (SOTIF), UL 4600 or any other standard.
- Safety metrics such as time-to-collision are simplified surrogate measures. A PASS
  means only that the configured requirements held in this simulator for this run.

## Reproducibility

- Bit-identical reproduction is expected for the same seed, configuration and dependency
  versions. The golden-run test checks it for six reference runs on Windows and Linux
  (x86-64) in CI. Other CPU architectures, other dependency versions and scenarios
  outside the golden set are not checked; there, floating-point differences in maths
  libraries could cause small deviations.
- Until version 0.1.1 the trigonometry of lane changes depended on the platform, so cut-in
  traces could differ in the last digit between Windows and Linux (ADR-042). The datasets
  `initial_v1` and `large_v1`, and every number reported from them, were generated with
  version 0.1.0 on Windows and have not been regenerated. In the regenerated sample the
  change is at most 2.3e-16 in any recorded value, and no verdict changed.
- Collision checks still use HighwayEnv's own numpy trigonometry. They decide only whether
  two vehicles touch; a platform difference would need a contact within rounding error.
  The safety metrics use the C library for the footprint of a rotated vehicle, so a stored
  clearance can differ in its last digit between platforms.
- The golden check compares exact bits. A future dependency or platform that differs only
  in the last digit of a float fails it, by design; such a difference must be
  investigated and accepted explicitly, not absorbed by a tolerance.
- The adapter relies on HighwayEnv internals. The version is pinned below 1.13 and a
  contract test checks those internals, but a HighwayEnv upgrade still needs the manual
  procedure in `docs/simulation.md`.
- The scripted scenarios draw no random numbers, so the seed currently does not change
  a trajectory.
- The run metadata holds a wall-clock timestamp, so two result files of the same run
  are equal in content but not byte-identical.

## Release evaluation and deployment

- The test scenarios of `release_test_v1` are new, but they come from the same simulator, the same
  controller and the same ranges of scenario and fault parameters as the training data. The
  results say nothing about other simulators, faults or vehicles.
- One author designed the faults and the features. The features contain no label, but they were
  chosen by someone who knew which kinds of fault exist.
- The training data was made with version 0.1.0 and the test data with 0.1.1. They can differ in
  the last digit of cut-in traces (see Reproducibility).
- HDBSCAN is fitted on training and test failures together, without labels, because it cannot
  assign new points. Its results are therefore not a prediction for unseen runs. K-Means is.
- Runtime and memory were measured on one laptop.
- The dashboard has no login, so the container must not be published on a network.
- Starting any command takes about 11 s on the test laptop, even `--help`, because it loads the learning and agent
  libraries first. Most of the wait for a single short simulation is this start.
- The diagnosis by comparison with passing runs (`label_free`) needs passing development runs of
  every scenario type. The sample store has too few, so the quick demo uses the trained model.
- Pillow 13.0.0 has a published vulnerability in its `ImageMath` module (CVE-2026-137940) without a
  fixed version on 2026-12-31. The project does not use that module.
- The project has no licence yet.

## Data

- All data is generated by this project's simulations. No proprietary automotive code or
  datasets are used, and no real-world driving data is included.
