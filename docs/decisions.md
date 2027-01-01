# Architecture decisions

Decisions are recorded here in order. A decision is not edited after it is accepted; a
later decision supersedes it and says so.

Template:

```
## ADR-NNN: Title
Date: YYYY-MM-DD. Status: Proposed | Accepted | Superseded by ADR-NNN.
Context: what forces the decision.
Decision: what was chosen.
Consequences: what follows, including the costs.
```

## ADR-001: uv, Python 3.11 and a src layout

Date: 2026-12-15. Status: Accepted.

Context: The project needs locked, repeatable environments and an importable package
that tests exercise as installed.

Decision: Manage the project with uv and commit `uv.lock`. Pin Python to 3.11
(`requires-python = ">=3.11,<3.12"`). Use a src layout with the package `autotrace_ai`.

Consequences: One command (`uv sync`) rebuilds the environment. Tests cannot
accidentally import from the working directory. Other Python versions are unsupported
until they are tested and the pin is widened by a new decision.

## ADR-002: Dependencies are added in the phase that needs them

Date: 2026-12-15. Status: Accepted.

Context: The full stack is large (HighwayEnv, DuckDB, scikit-learn, LangGraph,
Streamlit, optionally PyTorch). Installing it all at once slows CI and hides which
module needs what.

Decision: Phase 0 installs only Pydantic and PyYAML at runtime, and Pytest, Ruff, mypy
and type stubs for development. Each later phase adds its own dependencies, as listed
in the roadmap.

Consequences: The lock file changes in most phases. PyTorch stays out of the default
install and will be an optional extra.

## ADR-003: Strict, immutable Pydantic configuration with a canonical hash

Date: 2026-12-15. Status: Accepted.

Context: Runs must be identified by the configuration that produced them, and a
mistyped key must not be silently ignored.

Decision: Configuration models are frozen and forbid unknown keys. The configuration
hash is the SHA-256 of the JSON dump with sorted keys and compact separators. Paths
are serialized with forward slashes.

Consequences: The hash is independent of key order and operating system. Any change to
a default value or a new field changes the hash of every configuration, which is
intended: such runs are not comparable without checking. Output paths are part of the
hash for now; if that proves too strict, a later decision can exclude them.

## ADR-004: Ground truth is separated from observable data in code and storage

Date: 2026-12-15. Status: Accepted.

Context: The diagnosis is only meaningful if it cannot see the injected fault. A
convention alone is easy to break by accident.

Decision: Telemetry has two channels written to separate Parquet files. Fault labels
and fault parameters exist only in the ground-truth channel. Blind subpackages
(`diagnosis`, `counterfactual`, `minimization`, `regression`, `agents`, `dashboard`)
must not import `faults` or read the ground-truth store. Scoring against ground truth
is a separate offline step. An automated import check will enforce this no later than
Phase 5.

Consequences: Some data is stored twice, for example true and perceived object states.
Evaluation code needs its own entry point. The boundary can be tested.

## ADR-005: Safety metrics and verdicts are deterministic and LLM-free

Date: 2026-12-15. Status: Accepted.

Context: Safety numbers must be repeatable and auditable. LLM output is neither.

Decision: The `safety` package and the counterfactual verdict rule are pure,
deterministic code with no ML or LLM dependency. The agent obtains these values through
tools and cannot alter them. The workflow must also run with a deterministic policy in
place of the LLM.

Consequences: Tests and CI need no API key. The agent adds orchestration and
explanation, not measurement.

## ADR-006: Findings carry one of three statuses

Date: 2026-12-15. Status: Accepted.

Context: Calling an ML output a "root cause" overstates what a correlational method in
a simulator can show.

Decision: Every finding is a hypothesis, a supported contributing factor or
inconclusive. Only counterfactual evidence moves a hypothesis to supported.

Consequences: Reports and the dashboard must display the status. Some failures will end
as inconclusive, and that is reported as such.

## ADR-007: SI units internally

Date: 2026-12-15. Status: Accepted.

Context: Mixed units (km/h and m/s, degrees and radians) are a common source of silent errors.

Decision: All internal quantities are SI. Conversion happens only at input and output
boundaries. Names carry a unit suffix where the unit is not obvious.

Consequences: Display code converts for readability, for example to km/h.

## ADR-008: Ruff for lint and format, mypy in strict mode

Date: 2026-12-15. Status: Accepted.

Context: The task calls for Ruff and basic type checking.

Decision: Ruff handles linting and formatting, with Google-style docstring rules
enabled for `src`. mypy runs in strict mode with the Pydantic plugin over `src` and `tests`.

Consequences: Strict typing costs some effort when untyped third-party libraries
arrive; per-module overrides will be recorded here when needed.

## ADR-009: Roadmap renumbered; schemas and interfaces come before simulation

Date: 2026-12-15. Status: Accepted.

Context: The first roadmap went from the foundation (Phase 0) straight to a simulation
harness. The data contracts would then have been shaped by HighwayEnv.

Decision: Insert a phase that defines schemas and interfaces before any simulator code,
and number the foundation as Phase 1. Old to new: 0 to 1; new 2; 1 to 3; 2 to 4; 3 to 5;
4 to 6; 5 to 7; 6 to 8; 7 to 9; 8 to 10; 9 to 11; 10 to 12; 11 to 13; 12 to 14.

Consequences: Phase numbers in ADR-001 to ADR-008 use the old numbering; "Phase 5" in
ADR-004 is now Phase 7. The simulator adapter is written against fixed contracts.

## ADR-010: Hidden data has its own package and three visibility tiers

Date: 2026-12-15. Status: Accepted. Refines ADR-004.

Context: ADR-004 separated "observable" from "ground truth". Two things were unclear:
where fault configuration lives, and whether the safety metrics may use true distances.
If metrics used the perceived distance, a distance bias fault could hide a collision
course from the oracle. If true distances were public, a diagnosis could subtract
perceived from true and read the fault off directly.

Decision: Public models live in `autotrace_ai.schemas`. Hidden models live in
`autotrace_ai.ground_truth`, in two tiers: true kinematics and safety metric values
(`reference`), read by the execution loop and the safety oracle; and fault labels
(`faults`), read by fault injection and offline scoring. The oracle hands the blind
side a `FailureSignature` that holds violated requirements, the time of the first
violation and ego-measured context, and no true distance or speed. The experiment hash
is private, because it differs between nominal and faulty runs of one scenario.
A test enforces the import boundary now, ahead of the ML phase.

Consequences: The safety oracle moves from the blind side to the execution side. The
diagnosis cannot use metric values such as the minimum true gap as features. The time
of first violation is truth-derived and public; this is accepted and listed as a limitation.

## ADR-011: Interfaces are Protocols over simulator-independent schemas

Date: 2026-12-15. Status: Accepted.

Context: HighwayEnv is the first simulator; CARLA is a possible second. The diagnosis
must not depend on either.

Decision: The six component interfaces are `typing.Protocol` classes. Only
`SimulationBackend` may touch a simulator, and it returns `WorldState`: SI units,
road-aligned coordinates, lane 0 rightmost. No simulator type appears in any schema
or interface. The backend is step-based (`reset`, `step`, `close`); the run loop,
observation, fault injection, control and recording are shared by all backends.

Consequences: An adapter owns all unit and frame conversion. A new backend needs no
inheritance and no change downstream. The `WorldState` abstraction limits scenarios to
what a road-aligned frame can express.

## ADR-012: Scenario hash covers behaviour, in canonical order

Date: 2026-12-15. Status: Accepted. Extends ADR-003.

Context: The hash identifies a scenario across files, machines and counterfactual
variants. It should change when behaviour can change and only then.

Decision: `scenario_hash` is the SHA-256 of the canonical JSON of the validated model,
without `name` and `description`. Actors, events and requirements are sorted during
validation, so file order does not matter. Defaults are part of the hash. The seed is
part of the scenario. Negative zero is hashed as zero. Golden hashes of the three
example scenarios are pinned in a test.

Consequences: Renaming a scenario keeps its hash. Changing a default value or adding a
field changes every hash, which the golden test makes visible. One scenario run with
two seeds has two hashes.

## ADR-013: The data dictionary is generated from the models

Date: 2026-12-15. Status: Accepted.

Context: A hand-written field reference goes stale as soon as a model changes.

Decision: `docs/data_dictionary.md` is produced by `python -m autotrace_ai.data_dictionary`
from field names, types, constraints and descriptions. Units are derived from field-name
suffixes. A test fails if the file differs from the generator output or if a field
lacks a description or a unit suffix.

Consequences: Every field must have a description. Conventions and cross-field rules
are prose inside the generator and still need manual upkeep.

## ADR-014: HighwayEnv adapter subclasses AbstractEnv and owns the physics loop

Date: 2026-12-15. Status: Accepted.

Context: HighwayEnv's ready-made environments spawn random IDM traffic, cap speeds at
40 m/s, let braking vehicles reverse, count physics steps by floating-point floor
division and compute a pandas-based observation on every step. AutoTrace needs scripted,
repeatable scenes and true vehicle state.

Decision: The adapter subclasses HighwayEnv's `AbstractEnv`, so seeding, the action type,
the road, the vehicle model, collision checks and the offscreen viewer are HighwayEnv's
own. It overrides scene construction (from `ScenarioConfig`), the physics loop (step
count from the schema, early stop at ego collision) and `step` (no observation, no
reward). Vehicles subclass HighwayEnv's kinematic `Vehicle` to take scenario geometry and
limits and to floor speed at zero. Traffic actors are scripted at physics rate. Ego
commands use `ContinuousAction` with ranges equal to the vehicle limits. All of this
lives in one module; HighwayEnv is not patched.

Consequences: Runs are about 20 to 40 times faster than with HighwayEnv's observation
enabled, and scenes are fully determined by the schema. The adapter depends on
HighwayEnv internals (`_simulate`, `_reset`, `Vehicle.step`), so an upgrade may break
it; the version is pinned by `uv.lock` and the integration tests will show breakage.

## ADR-015: mypy override for HighwayEnv

Date: 2026-12-15. Status: Accepted. Applies ADR-008.

Context: highway-env ships no type information. Strict mypy rejects importing it and
subclassing its classes.

Decision: `ignore_missing_imports` for `highway_env.*` in `pyproject.toml`, and
`# type: ignore[misc]` on the two classes that subclass HighwayEnv types. Values read
from HighwayEnv are converted with `float()`/`int()` before they enter a schema.

Consequences: Type checking does not cover calls into HighwayEnv. The schema validation
of every `WorldState` and the integration tests compensate.

## ADR-016: Telemetry and true state are aligned, one entry per control step

Date: 2026-12-15. Status: Accepted.

Context: The run loop produces states after each backend step and commands after each
controller call. The telemetry and the trace must be joinable by step index.

Decision: `run_scenario` records the true state, the observation and the command at
every control step, including the final state. The command recorded with the final state
was computed but not applied, because the run ended. A collision ends the run at the
physics step where it happens, so the last step may be shorter than a control period.

Consequences: Telemetry and trace always have the same length and step indices. Analyses
must not treat the final command as applied.

## ADR-017: Golden runs with exact digests; HighwayEnv contract and pin

Date: 2026-12-16. Status: Accepted. Extends ADR-014.

Context: Repeatability was tested on one machine only, and the adapter depends on
HighwayEnv internals that a release may change without notice, either breaking the
adapter or silently changing results.

Decision: A run's true-state trace is identified by a SHA-256 digest of its canonical
JSON, in which floats are exact. Six reference runs (three scenarios, two controllers)
are stored in `tests/golden/simulation_runs.json` with whole-trace and per-step digests.
The golden test requires bit-identical results and runs in CI on Linux and Windows
against the same file. Comparison is exact rather than within a tolerance: any
difference must be found and accepted explicitly. HighwayEnv is pinned below the next
minor release, and a contract test checks each internal the adapter uses by name.

Consequences: Cross-platform agreement and unintended behaviour changes are detected
automatically, and a mismatch names the first differing control step. Any intended
change to simulation behaviour requires regenerating the golden file, which makes it
visible in review. A platform or dependency that differs only in rounding fails the
test until someone decides; if that happens, per-platform golden files are the fallback,
not a tolerance.


## ADR-018: ACC and AEB controllers inserted as Phase 4

Date: 2026-12-17. Status: Accepted. Renumbers the roadmap again, as ADR-009 did.

Context: The controller under test was a stateless linear test controller from Phase 3.
Fault injection, diagnosis and counterfactuals need a realistic system under test with
states and an emergency function, before telemetry storage.

Decision: A new Phase 4, ACC and AEB controllers, is inserted. Old phases 4 to 14 become
5 to 15. Roadmap, requirements, architecture and the placeholder package docstrings use
the new numbers; ADRs written earlier keep the numbers that were valid when they were
written.

Consequences: Telemetry storage is now Phase 5, safety metrics Phase 6 and fault
injection Phase 7.

## ADR-019: Controller configuration, named tuning and recorded status

Date: 2026-12-17. Status: Accepted. Supersedes the flat `ControllerConfig` of Phase 2.

Context: The controller needs a reusable, named tuning (`v1_clean`) while the set speed
differs per scenario. Every run must stay reproducible from its scenario hash, and the
telemetry must show the requested acceleration, state and AEB activation.

Decision: `ControllerConfig` holds the set speed and a nested `ControllerParameters`
(the tuning, with a `name`). Each example scenario embeds the full tuning, so the
scenario hash covers it; `configs/controllers/v1_clean.json` is the reference copy and
a test checks the scenarios against it. `DrivingController` gains `status()`, and the
run loop stores its result in `TelemetrySample.controller_status`. The Phase 3
`SimpleAdaptiveCruiseController` is removed: its law is the ACC part of the new
controller.

Consequences: Changing the tuning changes the scenario hash, by design. The golden
scenario hashes and golden runs were regenerated deliberately on 2026-12-17. Swapping
tunings without editing files is done with `--controller-parameters`. Controllers
without internal state return `None` from `status()`.

## ADR-020: AEB uses an estimated lead deceleration; AEB is exempt from the jerk limit

Date: 2026-12-17. Status: Accepted.

Context: With a needed-deceleration criterion that assumed a constant-speed lead, AEB
triggered 3.2 s after an 8 m/s² lead stop and the true gap fell to 0.54 m. A higher TTC
threshold fixed that but triggered AEB in ordinary stop-and-go traffic. A comfort jerk
limit of 2.5 m/s³ would need 3.2 s to reach full AEB braking.

Decision: The controller estimates the lead acceleration from consecutive observations
(plain difference, reset when the gap jumps, which indicates a different vehicle). The
AEB's needed deceleration is the larger of the constant-speed and the lead-stops
estimates. AEB commands full braking immediately; the jerk limit applies to every other
command, including the release from AEB. Drive-off from standstill needs a clear path,
so the ego does not creep up to a stopped vehicle.

Consequences: In emergency braking, AEB triggers 1.0 s after the lead starts braking
and the ego stops 32.6 m behind it; no example scenario triggers AEB otherwise. The
unfiltered estimate makes the AEB sensitive to relative-speed errors, which is useful
for the fault-injection phase and documented as a limitation.

## ADR-021: Telemetry plots with matplotlib, evaluated from ground truth

Date: 2026-12-17. Status: Accepted. The dashboard of Phase 13 remains Plotly.

Context: The controller phase asks for plots of speed, following distance and
acceleration from actual runs, without a display, before the dashboard exists.

Decision: `simulation.plots` draws a static PNG with matplotlib's Agg backend
(`autotrace-ai simulate --plot`). Speed and gap come from the true-state trace, so the
evaluation is independent of what the controller perceived; requests and state come
from the public telemetry. Panels share the time axis and each has one y-scale.
matplotlib, already installed through HighwayEnv, becomes an explicit dependency.

Consequences: Plots are reproducible from the command line. They are written under
`data/`, which is git-ignored, except the three nominal plots committed in
`docs/images/controllers/` for the documentation.

## ADR-022: Scenarios and fault injection brought forward to Phase 5

Date: 2026-12-17. Status: Accepted. Changes the order of the roadmap; phase count stays 15.

Context: The next requested phase is configurable scenarios and synthetic fault
injection, before telemetry storage and safety metrics. Injection needs only the run
loop and the controller, both of which exist.

Decision: Phase 5 becomes "Scenarios and fault injection". Telemetry storage moves from
5 to 6. Safety metrics move from 6 to 7 and take over the fault campaign runner from the
old Phase 7, because a campaign is useful only once runs are stored and judged.
Phases 8 to 15 keep their numbers. ADRs written earlier keep the numbers that were valid
when they were written.

Consequences: Requirements FR-03 and FR-04 are Phase 6, FR-05 is Phase 7, FR-06 is
Phase 5 (campaigns Phase 7), and the new FR-17 is Phase 5. Fault runs are kept in memory
until Phase 6, and no safety verdict exists until Phase 7, so this phase reports
observations only.

## ADR-023: Semantics of the synthetic fault mechanisms

Date: 2026-12-17. Status: Accepted.

Context: "Braking response delay" and "observation delay" admit several definitions. A
delay that starts mid-run can deliver old values again, and a delay line must say what
it outputs before it has history and after a reset. The choices change results, so they
must be fixed and documented.

Decision:

- **F01 delays only the brake part** of the longitudinal command. The command is split
  into `max(a, 0)` (immediate) and `min(a, 0)` (delayed), and the two are summed.
  Throttle release is immediate; a released brake keeps acting for the delay.
- **F02 adds a constant bias** to the perceived gap, clipped to the schema range. It does
  not change detection.
- **F03 delays the relative speed only**, per track. Losing the lead empties the buffer.
  A lead change without loss continues the track.
- **Both delays use one `DelayLine`.**
  - A value arrives at `s + d` if it was pushed at or after activation, else at `s`.
  - A read returns the newest arrived value.
  - Before anything has arrived, the oldest value is returned.
  - At activation the output holds; it never goes back in time.
  - Delays round up to the control period.

Consequences: The behaviour is fully specified, tested with hand-written inputs, and
reproduced exactly in closed loop. Alternatives (delaying the whole command, adding a
perception latency to every field) are not modelled; they would be new mechanisms with
their own codes.

## ADR-024: Public component interventions, private fault-to-component mapping

Date: 2026-12-17. Status: Accepted.

Context: Phase 9 must test a hypothesis such as "the distance measurement is biased" by
re-running a scenario with that path made ideal. The counterfactual code is blind and
must not read the fault configuration.

Decision:

- The public `Intervention` names components (`brake_actuation`, `distance_sensing`,
  `relative_speed_sensing`) to restore to nominal.
- The injector, on the execution side, maps each fault type to its component (privately)
  and turns a configured mechanism off when its component is restored. It does not tell
  the requester whether anything was configured.
- The hidden label records the intervention.

Consequences:

- Restoring the faulty component reproduces the nominal run bit for bit.
- Restoring other components changes nothing.
- The blind side learns only from the outcome, as a counterfactual should.
- The component list reveals the hypothesis space of mechanisms, but no run's fault.
  Diagnosis needs that hypothesis space anyway.

## ADR-025: Background actors and feasibility checks outside the schema

Date: 2026-12-17. Status: Accepted. Changes the scenario hash of every scenario.

Context: Scenario minimization needs to know which actors are optional. Some infeasible
scenarios pass schema validation, for example scripted actors that drive into each other
or a lane change while stopped.

Decision:

- **Background flag.** `TrafficActorConfig.background` (default false) marks optional
  traffic. The scenario-type rules count only the other actors, so `without_background()`
  always returns a valid scenario.
- **Feasibility outside the schema.** `scenarios.check_feasibility` predicts the scripted
  actors with the backend's own integration rule and checks placement, lane-change speed
  and actor-actor conflicts (1 m margin). It is separate from schema validation, because
  it costs a simulation-like loop, does not predict the ego, and would make every
  schema load slower.
- **Who enforces it.** Builders, experiment runs, pairs and `compare` enforce it;
  `simulate` does not.

Consequences: The new field is part of the canonical JSON, so the three golden scenario
hashes changed (to `ca79edaf…`, `3f02876a…`, `2ad1649d…`). No simulated trace changed;
the golden trace digests are identical.

## ADR-026: Signal trace kept apart from the true-state trace

Date: 2026-12-17. Status: Accepted.

Context: The phase asks to record ground-truth and controller-observed signals. The
public telemetry already holds what the controller saw and commanded. The true
observation and the applied command reveal a fault directly and must stay private.

Decision: A private `SignalTrace` (one `SignalSample` per control step, with the true
and perceived observation and the commanded and applied action) is returned in
`RunOutcome.signals`, next to the `GroundTruthTrace`, not inside it.

Consequences: The trace digest still covers true kinematics only, so the golden runs
were unchanged by this phase. Storage (Phase 6) will write the signal trace as its own
private file.

## ADR-027: Telemetry recording and safety evaluation brought forward to Phase 6

Date: 2026-12-17. Status: Accepted. Changes the order of the roadmap; phase count stays 15.

Context: The next requested phase is telemetry recording and deterministic safety
evaluation, before storage. Evaluation needs only the in-memory records of a run, all of
which exist since Phase 5.

Decision: Phase 6 becomes "Telemetry recording and deterministic safety evaluation".
Telemetry storage moves from 6 to 7 and joins the fault campaigns, which were already in
Phase 7. Phases 8 to 15 keep their numbers. ADRs written earlier keep the numbers that
were valid when they were written.

Consequences: FR-03 and FR-05 are Phase 6; FR-04 and the campaigns of FR-06 are
Phase 7. The manifest and file-separation criteria moved from FR-03 to FR-04. Runs and
evaluations stay in memory until Phase 7.

## ADR-028: The telemetry table is ground truth

Date: 2026-12-17. Status: Accepted.

Context: The phase asks for true and observed distance and relative velocity, positions
of ego and target, and the actual acceleration in one time series. The public
`TelemetrySample` deliberately lacks the true values: their difference from the observed
values would reveal an observation fault.

Decision:

- **Private table.** `TelemetryTable` (one `TelemetryRow` per control step) lives in
  `ground_truth.telemetry` and is built after the run by `telemetry.build_telemetry`
  from the public result, the true-state trace and the signal trace. The three records
  are cross-checked first.
- **Field metadata.** Each field carries a visibility tier (public or ground truth) and
  an availability rule in its JSON schema metadata. The data dictionary renders both.
- **No recorder yet.** The `TelemetryRecorder` protocol stays unimplemented: the table is
  derived from the three records, so a per-step recorder would add nothing until
  storage exists.

Consequences:

- Blind code cannot import the table.
- The trace digest and the golden runs are unchanged.
- Fault labels are not in the table, so the oracle remains label-free.

## ADR-029: Target and clearance from heading-aware boxes and lateral overlap

Date: 2026-12-17. Status: Accepted.

Context: The controller's sensor treats a vehicle as the lead once its centre is in the
ego lane, and centre-to-centre distance overstates the gap by half of both vehicle
lengths. An oracle with the same simplifications could not see a cut-in conflict before
the sensor does, and would rate gaps as several metres larger than they are.

Decision:

- **Footprint.** Each vehicle's footprint is the axis-aligned bounding box of its
  rotated rectangle.
- **In path.** A vehicle is in the ego's path when the boxes overlap across the road by
  more than `lateral_overlap_margin_m` (0 m).
- **Target.** The target is the in-path vehicle ahead with the smallest clearance; on a
  tie, the smaller id.
- **Clearance.** Clearance is bumper to bumper and signed.
- **Collision partner.** The partner of a collision is the actor whose box is closest to
  the ego's box.

Consequences:

- **Earlier conflicts.** In `cut_in_close` the oracle finds the conflict at 5.30 s, 0.3 s
  before the sensor reports a lead.
- **Conservative boxes.** During a lane change a box is up to about 0.6 m larger than
  the rectangle.
- **Background traffic.** Background traffic in adjacent lanes is never the target.

## ADR-030: Metric definitions: TTC, time headway, brake response, jerk and exposure

Date: 2026-12-17. Status: Accepted.

Context: TTC is undefined when vehicles do not close, and naive implementations return
infinity, a negative value or a huge number. Headway diverges at standstill. "Brake
response time" and "jerk" have several reasonable definitions.

Decision:

- **TTC.**
  - `d / c` for closing speed `c > 0.1 m/s`.
  - `0` for `d ≤ 0`.
  - Undefined for no target, a non-closing or slowly closing target, and both
    vehicles stationary.
  - Undefined samples are skipped, never replaced by infinity.
- **Time headway.** `max(d, 0) / v_ego` for `v_ego ≥ 1 m/s`.
- **Brake response.**
  - The stimulus is the target starting to brake at 2 m/s² or more, or a new closing
    target in the path.
  - The response is the ego's actual deceleration reaching 0.5 m/s².
  - The worst episode counts. An unanswered stimulus is a lower bound.
- **Jerk.** A central difference of consecutive mean accelerations, from the third
  sample.
- **Exposure.** The time below the critical TTC holds each sample's condition until the
  next sample.
- **Settings.** All settings are one `SafetyEvaluationConfig` (`eval_v1`) with a hash,
  documented as research assumptions.

Consequences: Every metric is a plain function with analytic tests. The definitions are
choices; other definitions would give other numbers. The jerk includes the arrival at
standstill, which dominates the maximum in emergency braking.

## ADR-031: Three-valued requirement status and a verdict that missing data cannot pass

Date: 2026-12-17. Status: Accepted.

Context: A metric can be missing (no target), unmeasurable (bad data) or only bounded
(censored brake response). A boolean "satisfied" would have to guess in each case, and
a wrong guess could turn missing data into a pass.

Decision:

- **Metric status.** Metrics carry `valid`, `lower_bound`, `not_applicable` or
  `invalid`.
- **Requirement status.** Requirements are SATISFIED, VIOLATED or UNDETERMINED:
  - not applicable satisfies, with a note;
  - invalid is undetermined;
  - a lower bound violates only if it already exceeds the limit, otherwise it is
    undetermined.
- **Verdict.**
  - Unjudgeable data gives INVALID.
  - Otherwise, any violation gives FAIL.
  - Otherwise, any undetermined requirement, or no requirement at all, gives INVALID.
  - Otherwise, PASS.
- **Grid tolerance.** Time metrics on the physics grid compare with a 1e-9 s tolerance.

Consequences:

- A FAIL is reported even when other requirements are undetermined, because one
  violation is enough.
- A PASS requires every requirement to be positively satisfied.
- A faulty run can pass and a nominal run can fail.

## ADR-032: SafetyMetricResult status and a new SafetyMetricEvaluator signature

Date: 2026-12-17. Status: Accepted. Changes a private schema and an interface defined in
Phase 2.

Context: The Phase 2 `SafetyMetricResult` had a boolean `satisfied`, and the
`SafetyMetricEvaluator` protocol took the public result and the trace and returned one
result per requirement. Neither can express an undetermined requirement, nor return the
metrics and the verdict together.

Decision:

- **Result schema.** `SafetyMetricResult` moves from `ground_truth.reference` to
  `ground_truth.evaluation`. `satisfied` is replaced by `status`, and the result gains
  `unit`, `first_violation_time_s`, `actor_id` and `note`.
- **Protocol.** `SafetyMetricEvaluator.evaluate(table, requirements)` returns a
  `SafetyEvaluation` with metrics, requirement results, verdict, invalid reasons and
  the settings hash.
- **Schema version.** It stays at 1, because nothing had been persisted with the old
  model.

Consequences: Code written against the Phase 2 protocol must change; within this
repository, only the interface tests did. The protocol now takes the table, so an
evaluator never re-derives geometry from the raw trace.

## ADR-033: Failure signature carries the affected actor and an event pattern

Date: 2026-12-17. Status: Accepted.

Context: The phase asks for failure signatures with violation type, affected actor and
event pattern, for later diagnosis. The signature is public, so it must not carry true
distances or speeds.

Decision:

- **New fields.** `FailureSignature` gains `affected_actor_id` and `event_pattern`: up to
  500 time-ordered `SignatureEvent`s.
- **Event kinds.** Scenario event, controller state change, AEB activated or released,
  requirement violation, collision.
- **Failure mode.** The failure mode is the most severe violated metric, ranked by
  `FailureMode.severity_rank`. New modes cover brake response, critical-TTC exposure,
  deceleration and jerk violations.

Consequences:

- The blind side sees what happened and when, but not how close it was.
- As before, violation times derive from true kinematics; this is documented in
  limitations.

## ADR-034: DuckDB catalogs and Parquet files, in a public and a ground-truth half

Date: 2026-12-17. Status: Accepted.

Context: Phase 7 stores scenarios, runs, telemetry, safety metrics, fault labels and
dataset manifests, and must keep benchmark ground truth apart from public diagnostic
data. Runs must be queryable across a dataset without loading them all into Python.
The roadmap planned pandas, pyarrow and DuckDB, and one directory per run.

Decision:

- **Dependencies.** Add `duckdb` and `pyarrow`, not pandas: Arrow builds and reads the
  files, DuckDB queries them, and nothing yet needs a data frame. pyarrow ships no type
  information, so mypy ignores its missing imports, as for HighwayEnv.
- **Two halves.** A store is a directory with `public/` and `ground_truth/`, each with
  its own DuckDB catalog and its own Parquet files. No file holds both kinds of data, so
  the public half can be copied or shared alone. This replaces the per-run directory
  sketched in the architecture document.
- **Per-run Parquet, catalog rows.** Long per-step data (public telemetry, telemetry
  table, true-state trace, signal trace) goes to one Parquet file per run and tier;
  everything else is rows in the catalogs, with the full model as JSON next to the
  queryable columns. Nested model fields become flat columns joined with `__`.
- **Small catalog blocks.** Catalogs are attached with a 16 kB block size, which keeps
  a new catalog at about 0.4 MB instead of several MB.
- **Boundary.** `storage.public` and its helpers join the blind paths of
  `tests/integration/test_boundary.py`; `storage.private` and `datasets` join the fault-label
  readers. A runtime test checks that importing `storage.public` loads no ground truth.
- **Access.** Blind code reaches the public catalog through `PublicStore` and never
  opens the ground-truth catalog or files.

Consequences:

- Phase 8 reads its inputs from the public half only. The offline scorer opens the
  ground-truth half after the diagnosis is made.
- Each run costs four Parquet files of about 89 kB together.
- DuckDB's file format may change between major versions; the committed sample must
  then be regenerated.

## ADR-035: Run keys, opaque run identifiers and re-use instead of re-simulation

Date: 2026-12-17. Status: Accepted.

Context: Interrupted batches must resume, accidental duplicate simulations must be
avoided, and run identifiers must not reveal the fault.

Decision:

- **Run key.** A private SHA-256 over the scenario hash (which covers seed and
  controller), the fault configuration, the intervention and the versions that produce
  the numbers: the package version, the Python minor version, gymnasium, highway-env
  and numpy. Equal keys mean equal runs.
- **Run identifier.** `r` and 20 hex digits of a hash over the dataset seed and the run
  key. Without the seed it cannot be linked to a fault.
- **Duplicates.** A plan never holds a run key twice. A key already stored is re-used
  by later datasets with its existing identifier and is not simulated again.
- **Commit order.** Per run: Parquet files (atomic rename), then public rows, then one
  ground-truth transaction that also marks the plan entry. Only that transaction makes a
  run done; a resumed generation re-runs anything earlier and overwrites it.
- **Shuffled execution.** Runs execute in a seeded random order, so timestamps do not
  reveal which run of a pair is nominal.
- **Failures.** A simulator error is recorded as `simulation_failed` with verdict
  INVALID and the error text, never replaced by data, and is retried only on request.
- **Size guard.** Plans above 500 runs need explicit consent (`--allow-large`).

Consequences:

- Upgrading a simulation-relevant dependency, or bumping the package version, gives new
  run keys: nothing is re-used, and the committed sample must be regenerated.
- Re-using a run across datasets needs the same oracle settings, so a store keeps one
  oracle setting and one requirement set (ADR-036).

## ADR-036: One oracle setting per store

Date: 2026-12-17. Status: Accepted.

Context: A re-used run carries one stored verdict. If two datasets in a store were
judged by different oracle settings or requirement sets, a re-used verdict would be
wrong for one of them.

Decision: The first dataset fixes the store's oracle settings and requirement set in
`store_info`. Generating with others into the same store is refused
(`StoreSettingsError`).

Consequences: Comparing oracle settings needs a second store. The runs are simulated
again there, which is acceptable at about 0.5 s per run.

## ADR-037: Sampled base scenarios, rotated fault types and grouped partitions

Date: 2026-12-17. Status: Accepted.

Context: The dataset needs parameterised scenarios, nominal and faulty pairs, and
development, validation and held-out evaluation partitions in which no scenario family
is split.

Decision:

- **Sampling.** Each scenario type has a parameter space with ranges, constraints and a
  builder (`scenarios.sampling`, public). Latin hypercube sampling is the default; a
  rejected point is replaced by a constrained random draw. Random sampling is the
  alternative. All randomness comes from `numpy` generators spawned from the dataset
  seed, one stream per purpose (sampling, variants, faults, partitions, order).
- **Base scenarios and variants.** A sampled point is a base scenario with an identifier
  derived from its values. Variants jitter it by a few percent of each range and get
  their own seeds.
- **Faults.** Per variant: one nominal run and `faults_per_variant` faulty runs of
  distinct types, rotated so each type appears equally often per scenario type.
  Optional restoration runs restore the faulty component.
- **Partitions.** Base scenarios, not runs, are assigned: per scenario type, a seeded
  shuffle and a largest-remainder split, with at least one base scenario for every
  partition with a non-zero share when there are enough. Every run of a base scenario
  (variants, seeds, faults, interventions) is in its partition.
- **Public intervention.** Generated runs publish an empty intervention; the planned
  intervention stays in the private label, because a restored component names the
  fault.

Consequences:

- Scenario families do not leak between training and evaluation.
- The sampling ranges decide the failure rate; some nominal runs fail (documented in
  limitations).
- The paired structure itself is visible to blind code (runs sharing a scenario hash);
  Phase 8 has to account for it.

## ADR-038: Feature engineering in `autotrace_ai.ml`, with a restricted and an assisted set

Date: 2026-12-21. Status: Accepted.

Context: Phase 8 starts with exploratory analysis and reusable feature extraction. The
features must serve blind diagnosis, which may not see fault labels or true
kinematics, and also provide a simulator-assisted reference set that uses ground truth.

Decision:

- **Package.** Feature code lives in `src/autotrace_ai/ml/`. Its modules are blind
  except `ml.assisted`, which `ml/__init__` never imports.
  - Blind modules may not import `ground_truth`, `faults`, `safety`, `telemetry`,
    `storage.private`, `datasets`, `cli` or `ml.assisted`.
  - `tests/integration/test_boundary.py` checks their imports and what importing them loads.
- **Two sets.**
  - **Restricted** features use the public telemetry and the public scenario script.
  - **Assisted** features also use true kinematics. They read an explicit column list
    of each run's telemetry table, never the ground-truth catalog (labels,
    evaluations, plans), the traces or the signals. They also never read the
    fault-layer columns (`ideal_*`, `applied_acceleration_mps2`), whose difference to
    the observed or commanded value is the injected fault value.
  - Assisted tables are stored in the ground-truth half.
- **Registry.** Each feature is a `FeatureSpec`: name with unit suffix, unit, set,
  availability outside simulation, family, definition, interpretation, when NaN.
  `docs/feature_catalog.md` is generated from it.
- **Labels for analysis.** Joins of public data with labels for notebooks live in
  `datasets.analysis` (execution layer), not in `ml`.
- **Dependencies.**
  - `pandas` is used for feature tables and `scikit-learn` for imputation, scaling and
    grouped folds. scikit-learn has no type information, so it gets a mypy override.
  - Development only: `pandas-stubs`, plus `nbformat`, `nbclient` and `ipykernel` to
    execute the notebooks.

Consequences:

- A blind model can be trained on restricted tables without access to the ground-truth
  half; a test extracts them from a store that has only the public half.
- The assisted set is not label-free in effect: its residuals track injected values
  (Spearman 0.996 for the distance bias). It is a reference, never a diagnostic input.
- The safety oracle's functions are reused for the assisted safety features, so they
  equal the stored metrics.

## ADR-039: Anchor events, fixed windows and versioned feature tables

Date: 2026-12-21. Status: Accepted.

Context: Runs have different lengths (collisions end them early) and the decisive
moment falls at a different time in every sampled scenario. Features must be
reproducible and must not be silently reused after a definition changes.

Decision:

- **Anchor event.** The anchor is the first scripted event of a non-background actor
  that brakes or changes into the ego's lane; it is taken from the public scenario
  configuration.
- **Windows.** A fixed grid from 2 s before to 6 s after the anchor, at the control
  period. A `present` mask marks grid points the run does not cover (before its start,
  after an early end). Missing signals stay NaN.
- **Versioning.**
  - `FEATURE_PIPELINE_VERSION` names the feature definitions.
  - A specification hash covers the version, the specifications and the
    `FeatureConfig`.
  - Every table carries a `FeatureTableManifest` with run-set and content hashes and
    library versions, and is re-used only if specification and run set match.
  - File names carry the version.
- **Metadata is not a feature.** Grouping, partition, scenario type, trace length and
  anchor time are metadata columns. Trace length encodes collisions and stays out of
  the inputs.
- **Preprocessing.** Imputation (development median plus missingness indicators) and
  scaling are fitted on development rows only, with no way to fit on others.
  Cross-validation folds are grouped by base scenario.

Consequences:

- Event-aligned features need the scripted event times, so they are available on a
  proving ground but not from public-road logs (marked in the catalog).
- A change of thresholds or definitions produces a new specification hash and a fresh
  table; old versions remain side by side.

## ADR-040: Phase 8 delivered in two parts

Date: 2026-12-21. Status: Accepted.

Context: The Phase 8 request of 2026-12-21 asks for exploratory analysis and feature
engineering only. The roadmap's Phase 8 also includes anomaly detection, clustering,
classification and offline evaluation.

Decision: Phase 8 is split into two parts:

- **Part A** (exploratory analysis and features) is done now.
- **Part B** (diagnosis models and offline evaluation) follows when requested.

Phase numbers do not change.

Consequences: FR-07 is partly met. AC1 (feature extraction reads public data only) is
met. AC2 (ranked hypotheses) and AC3 (held-out evaluation) wait for Part B.

## ADR-041: Optional PyTorch in checks, and a blind autoencoder module

Date: 2026-12-30. Status: Accepted.

Context: PyTorch is an optional extra (ADR-002), but the autoencoder tests imported it
unconditionally and CI did not install it. Its package index was also open to every
dependency, which moved unrelated packages to that index and downgraded some. The
autoencoder module opened the ground-truth store, and clustering scores computed from
fault labels were written to the public half.

Decision:

- CI installs the `cpu` extra. Without it, the autoencoder tests are skipped and the
  type check still passes, through mypy overrides limited to `torch` and
  `ml.autoencoder`.
- The PyTorch index is `explicit`: only `torch` comes from it.
- `ml.autoencoder` is a blind module. `ml.assisted` supplies true-kinematics sequences
  through a loader that the caller passes in, and names the columns it reads.
- Benchmark results that use fault labels are stored in the ground-truth half, for
  restricted features too.

Consequences: Every `ml` module except `ml.assisted` is checked as blind, and a test
fails when a new one is not listed. Without PyTorch, `warn_unused_ignores` cannot hold
for the autoencoder module, so unused ignore comments there go unreported.

## ADR-042: Portable trigonometry for simulated states

Date: 2026-12-30. Status: Accepted.

Context: CI failed on Linux because the regenerated sample dataset differed from the
committed one in all six cut-in runs, by one unit in the last place. Replaying the
27,236 trigonometric calls of the three nominal runs on Linux gave another last digit in
18 of them: 17 in the steering of scripted lane changes (`math.sin`, `math.cos`,
`math.atan2`) and one in HighwayEnv's vehicle step (`numpy.cos`). Injecting the 17 values
into a Windows run reproduced the first differing step and value of the CI failure.

Decision:

- `simulation.portable_math` implements the functions with basic IEEE 754 arithmetic,
  after FDLIBM. The adapter uses it for every simulated state and repeats HighwayEnv's
  `Vehicle.step` with it.
- The exact comparison stays; no tolerance is introduced.
- The package version becomes 0.1.1, because equal run keys must mean equal runs
  (ADR-035). The sample dataset and the two cut-in golden runs were regenerated.

Consequences: Datasets generated with 0.1.0 keep their identifiers and are never mixed
with new runs. `Vehicle.step` is now copied code: a contract test compares it with the
installed HighwayEnv. A test pins the exact bits of the functions on both CI platforms.

## ADR-043: Autoencoder that keeps the time axis, compared through one pipeline

Date: 2026-12-30. Status: Accepted.

Context: The first autoencoder averaged the encoded sequence over time and repeated one
vector in the decoder, so away from the window edges its output was constant. Its error
on held-out `large_v1` runs was 0.636, against 0.655 for the best flat line per run. The
shape tests passed. It was also compared with the engineered features after one training
seed, with another K-Means selection rule.

Decision:

- Two strided convolutions, then a linear layer over all remaining time positions; the
  decoder mirrors the encoder. The latent size stays 24.
- Learned embeddings are laid out as a feature table and clustered by
  `ml.clustering.cluster_dataset`, the same code the engineered features use.
- The report gives the held-out error next to the flat-line error, and the mean and
  range over three training seeds. Its findings are derived from the values.
- Checkpoints carry an architecture version and are loaded without executing pickled code.

Consequences: The held-out error on `large_v1` is 0.013 to 0.014. All six trainings
reached the limit of 300 epochs, with nearly flat validation loss. Agreement of the
clusters with the fault labels stays near chance (mean ARI 0.022 to 0.045), while
agreement with the scenario family is high (0.483 to 0.635): describing the motion well
is not the same as isolating a fault. Version 1 checkpoints are rejected.

## ADR-044: Failure clustering and its benchmark

Date: 2026-12-30. Status: Accepted. Records decisions taken on 2026-12-22 and a
correction of the report.

Context: Phase 8 part B starts with unsupervised structure in failed runs, before any
diagnosis model. The blind side may fit and select models but must not see fault labels.

Decision:

- `ml.clustering` is blind. It clusters failed runs with K-Means and HDBSCAN after
  development-fitted imputation, scaling and PCA. PCA size and cluster parameters are
  selected on development and validation failures by silhouette, for HDBSCAN minus a
  quarter of the noise rate.
- `benchmarks.clustering` alone reads fault labels, after fitting. Scenario agreement is
  always reported next to fault agreement.
- Silhouette is computed in the PCA space the model clustered in. The first report used
  only the first two dimensions, which gave 0.374 instead of 0.644 for assisted HDBSCAN.
  Assignments therefore store every coordinate (result schema version 2).
- Findings in the report are derived from the values. The first version contained fixed
  sentences that would have been wrong for other data.

Consequences: HDBSCAN is transductive, so its held-out assignments are not predictions.
Results stored in the older format must be regenerated with `autotrace-ai cluster`; the
`autoencoder` command says so before it trains.

## ADR-045: Diagnosis model trained on development labels only

Date: 2026-12-30. Status: Accepted. Changes the rule that ground truth is used only for
scoring.

Context: FR-07 asks for a ranked list of failure hypotheses. Clusters of failed runs agree
only weakly with the injected faults, so they do not name a mechanism. A supervised model
needs fault labels, which the project rules reserved for scoring.

Decision:

- `training` may read fault labels, but only of development runs. It reads them through
  one function that refuses any other run before opening the ground-truth store. The
  penalty is selected by cross-validation inside development, grouped by base scenario.
- Training, diagnosing and scoring are three commands. `diagnosis` stays blind: it gets
  the model as plain numbers from the public half and does not import `training`.
- The model is a logistic regression. In cross-validation on development data a random
  forest was no better, and the linear model can be stored and read without pickle.
- Diagnoses name components (`brake_actuation`, `distance_sensing`,
  `relative_speed_sensing`) or `no_component`, never faults, and the schema allows no
  status but hypothesis.
- A label-free baseline and a scenario-type-only reference are always reported next to
  the model. The baseline's settings were fixed before any scoring.
- Scores and anything else derived from held-out labels stay in the ground-truth half.

Consequences: The model file in the public half carries information about development
labels, by design. The evaluation partition of `large_v1` has been scored once; it cannot
serve as untouched data for a model that is changed because of the result.

## ADR-046: Blind counterfactual engine with a self-checking record

Date: 2026-12-30. Status: Accepted.

Context: FR-08 asks for failure hypotheses to be tested by simulation. The engine must
choose interventions without knowing the injected fault, and its findings must follow from
actual runs.

Decision:

- The engine is blind. It asks for runs through the protocol `CounterfactualSimulator` and
  gets back public telemetry, the verdict and the failure signature. The implementation in
  `faults.counterfactual` holds the hidden setup.
- True safety metrics are not part of the evidence, because a true distance next to an
  observed one would reveal a sensing fault. The oracle's metric comparison is written to
  the ground-truth half after the investigation, for the operator.
- A finding is derived from the runs by pure functions next to the schemas, and the models
  apply them again on every load. A status that does not follow is rejected.
- A repair that changes the run but not the failure is inconclusive, not "not supported":
  the component acted and may contribute jointly. It is "not supported" if the repair has
  no effect, or if the scenario fails with every component nominal anyway. A first version
  marked such components as not supported, which contradicted the joint finding of a pair.
- Easier environments are recorded as context and never change a status.
- Nothing is tested unless the original telemetry repeats bit for bit.
- `Intervention` was left as it is, because run keys and stored labels contain it.
  Environment changes are a separate schema.
- An investigation is written to its own folder with the layout of a store. A store the
  original comes from is opened read-only.
- Several faults at once are injected by chaining the existing injector. Dataset recipes
  and labels still hold one fault per run.

Consequences: An investigation costs five runs without pairs, a few seconds for the
example scenarios. Results are stored under an identifier that covers the telemetry, the
settings and the package version, so an identical request is answered from disk.

## ADR-047: Benchmark of learned and rule-based test orders

Date: 2026-12-30. Status: Accepted.

Context: The counterfactual engine tests hypotheses in a rule-based or random order. The
open question is whether machine learning finds a supported explanation with fewer
simulations, on scenarios it has not seen, and whether that repays its training.

Decision, written before any test failure was simulated:

- Every failure is investigated once, exhaustively, by the real engine. A strategy changes
  only the order of deterministic runs, so all orders are replayed on the same evidence. A
  test checks that the replay costs what the engine costs.
- Primary measure: tests up to the first supported finding, or all tests if there is none.
  Stopping at the first support gives every strategy the same evidence standard; quality is
  reported per budget, where strategies can differ.
- Primary comparison: `ml_outcome` against the rule with the fewest mean tests on
  development failures, with a paired 95% bootstrap interval over base scenarios. The
  comparison counts as shown only if the interval excludes zero. All rules are reported.
- `ml_outcome` learns from the outcomes of earlier investigations, not from fault labels.
  `ml_diagnosis` reuses the classifier of ADR-045 as it is.
- The rules include one that lets "the scenario fails anyway" compete for the first place
  and one fixed order. Without them, the engine's default, which always tests the scenario
  last, would be too weak a reference. A fixed order per scenario type was added after the
  development results and before any test failure was simulated: development failures
  showed that the type alone largely decides which test is useful.
- The evaluation partition of `large_v1` has been scored before (ADR-045), so the test
  failures come from a new recipe, `strategy_test_v1`: each scenario without a fault, with
  each of two faults, and with both.
- Leaving one scenario type out of the training tests a stronger form of "unseen".
- The stored development failures are simulated again before they are investigated.
  `large_v1` was generated with version 0.1.0, and some of its cut-in runs differ from the
  current version in the last digit. The exact reproduction check stays as it is.
- Nothing is tuned after the test failures are scored. A changed strategy needs a new recipe
  seed.

Consequences: The evidence in `data/strategy_benchmark` holds fault counts, so it is hidden
information and stays out of the repository. The learned strategy exists in the benchmark
only; the engine still offers the rule-guided and the random order.

## ADR-048: Scenario minimization by delta debugging with a strict failure predicate

Date: 2026-12-30. Status: Accepted.

Context: A failing scenario often holds traffic and events that have nothing to do with the
failure. Removing them must not swap the failure for another one, and the size of the result
must not be overstated.

Decision:

- The engine is blind. It uses the protocol `CounterfactualSimulator` with an empty
  intervention, so the execution side injects the original defect into every candidate.
- A failure is the same only if the requirements, affected actor, triggering event, event
  sequence and timing agree with the original. The verdict or the failure mode alone would
  accept an unrelated collision. Controller state changes are not compared, because they also
  follow irrelevant traffic.
- `ddmin` runs per level, coarse groups first, until a whole round changes nothing. A final
  check removes every remaining element on its own.
- A candidate is built from the original and the set of removed elements, so dependencies are
  resolved in one place and the order of removals does not matter.
- Invalid and infeasible candidates are rejected without a simulation and recorded.
- The claim about the result is derived from the recorded attempts by a pure function, and the
  result model applies it on every load. Unresolved runs prevent the claim of 1-minimality.
- Rounding numbers is optional and separate: it is no removal and takes no part in the claim.
- The ego, controller, requirements, seed and time steps are never simplified. They are the
  test subject and the test method.
- The hidden-run simulator refuses scenarios that end before a fault becomes active, because
  the defect would no longer be the original one.

Consequences: The strict predicate can keep more than a person would. A result is one folder
with the layout of a store, like an investigation. `write_runs` is shared between the two.

## ADR-049: Regression tests compare versions of the driving software

Date: 2026-12-30. Status: Accepted.

Context: A regression test needs something that can regress. Injected faults are hidden and
switched on from outside, so turning one off would not be a correction of the software.

Decision:

- Versions of the driving software are public configurations of real code in `systems`. Three
  carry an intentional defect of their own, and one corrects them. The fault injector is off.
- `HiddenSetup` can name a version, so minimization works on version failures unchanged.
- A case is a JSON definition with the scenario, seed, signature, requirements, recorded
  version and simulator version. One data-driven pytest module runs all of them. Generated
  Python would repeat the same code in every case.
- The recorded version must repeat the recorded failure under the strict predicate of ADR-048.
  If it does not, the comparison is invalid and the suite is not satisfied, because the case
  no longer proves that it detects the defect.
- The outcome is a pure function of the two runs, applied again on loading. A candidate that
  violates a requirement the baseline satisfies is a new regression, even if both fail.
- All requirements are judged for both versions. The runner has no option to relax any, and an
  edited definition does not match its hash.
- An unsatisfied suite has its own exit code, 3, so that it is never confused with a crash.
- Continuous integration is split into code quality and simulation. The simulation workflow
  also checks that a defective candidate is refused, so the gate itself is tested.

Consequences: A HighwayEnv upgrade makes every comparison invalid until the cases are exported
again. That is intended.

## ADR-050: The agent plans and words; engines and code decide what is true

Date: 2026-12-30. Status: Accepted.

Context: A language model can read a loosely worded request and choose a sensible next step. It
also invents numbers and overstates results. Tests and CI must work without one.

Decision:

- LangGraph holds the workflow, the loop limits and the interrupt for approval. A policy fills
  the gaps. The policy with fixed rules is the default and the fallback; the other asks a model.
- The model answers typed forms and gets no tool of its own. The toolbox validates arguments,
  counts simulations at the simulator and enforces approval, independently of the graph.
- The agent is blind. A new protocol, `StoredRunSimulators`, gives it simulators whose hidden
  setup stays in the execution layer. The safety tool returns the verdict, the failure signature
  and observed figures; true distances stay hidden.
- Findings are structured. Code checks references, numbers and statuses, and the record repeats
  the check on loading. A second model as a judge was rejected: it would need checking itself.
- The counterfactual engine was split into a session that advances one run at a time.
  `investigate` uses it too, so there is one implementation. A test compares both ways.
- `langchain-openai` with a base URL serves OpenRouter and similar services. Both libraries are
  normal dependencies, because the fixed rules use the graph as well.

Consequences: The check is about form, not meaning (see limitations). Free wording needs a
language model: the rules met 1 of 15 paraphrases.

## ADR-051: The dashboard is blind and starts experiments through a workbench

Date: 2026-12-31. Status: Accepted. Changes AC3 of FR-12.

Context: The dashboard was planned as a viewer. It is now also the place to run experiments,
which need the hidden setup of a run. Streamlit runs a page again after every click.

Decision:

- Pages stay in the blind package and call a `Workbench` protocol. The execution layer
  implements it and starts the application, as for the agent and the minimizer.
- The page with hidden labels is part of `benchmarks`, shows nothing until it is switched on, and
  no other page links to its content.
- Runs of the Simulation Lab have no injected fault and a setup chosen by the user, so their
  true metrics and trajectory are not hidden. They are kept in a store of their own.
- One process-wide worker runs experiments. An active request with equal input is joined, not
  repeated. The approval limit is the agent's, so there is one number.
- Caches are keyed by file size and modification time instead of a time limit.
- `investigate` accepts a selection of hypotheses. The rules for a status are unchanged; an
  unselected hypothesis stays untested. Selected investigations are stored apart from full ones.
- Plotly has no type stubs that accept its text axes, so mypy treats it as untyped.

Consequences: There is still one implementation of every engine and metric. Experiments wait for
each other, which is acceptable for one user.

## ADR-052: The release is measured on fresh scenarios, and deployed as one CPU container

Date: 2026-12-31. Status: Accepted.

Context: The evaluation part of `large_v1` has been scored several times, so it is no longer
untouched. The project had no single command to repeat its measurements and no deployment.

Decision:

- `release_test_v1` is a new dataset with its own seed and evaluation runs only. Models and
  settings come from the development and validation runs of `large_v1`. The evaluation stops if
  a test scenario occurs in any other recipe. Its results must not lead to tuning; a changed
  method needs a recipe with a new seed.
- `release-benchmark` runs independent sections and stores each with the hashes of its inputs, so
  an interrupted evaluation continues and stale results are not used. A section that did not
  run is shown as not run.
- Strategies are compared at equal numbers of simulations, the reproduction included.
- Minimized failures are simulated again and compared by code that the minimizer does not use.
- Runs are compared in everything they record except the time stamp of the run.
- The container holds the package, the configuration, the sample store and the trained
  diagnosis model. It needs no network. A second image with PyTorch was left out, because
  nothing in the workflow uses it.
- The model is committed (11 KB) instead of trained in the demo, which would need the large
  dataset. A test checks that it fits the current feature definitions.
- `quick-demo` calls the ordinary commands, so it cannot drift away from them.

Consequences: The shared simulator and the shared author of faults and features remain; a fresh
seed does not remove them (see limitations).

## ADR-053: The project is licensed under Apache 2.0

Date: 2027-01-01. Status: Accepted. Decided by the owner.

Context: The repository was public without a licence, so others could not reuse the code.

Decision: The Apache License, Version 2.0, in its unchanged text in `LICENSE`. It is permissive
like MIT and also grants patent rights explicitly. The copyright line is in the README. The
package metadata names the licence, and the wheel and the container image include its text.

Consequences: Others may use, change and distribute the code under the terms of the licence,
which excludes any warranty. The dependencies keep their own licences
([third_party_licenses.md](third_party_licenses.md)).
