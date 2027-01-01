# Requirements

Each requirement has an identifier, the roadmap phase that delivers it, and acceptance
criteria that can be checked by a test or an inspection. Phases are defined in
[roadmap.md](roadmap.md).

Status on 2026-12-31: every criterion is implemented except these. The full list with code
and tests is in [traceability.md](traceability.md).

- FR-02 AC1 is not met: there is no lateral controller.
- FR-10 AC1, FR-11 AC1 and FR-13 AC1 are partly met: regression cases are definitions run by one
  shared test, and the agent neither exports them nor names them in its report.
- NFR-05 AC1 is partly met: two result reports name no configuration hash.

## Terms

| Term | Meaning |
|---|---|
| Run | One execution of one scenario with one seed and one configuration. |
| Public data | What a real diagnostic system could see: scenario, ego motion, perceived lead vehicle, controller commands, and which requirement failed when. |
| True kinematics | The true state of every vehicle. Hidden from diagnosis; read by the safety oracle. |
| Fault label | The injected fault type and its parameters. Hidden from diagnosis; used only for offline scoring. |
| Ground truth | True kinematics and fault labels together. |
| Blind diagnosis | Diagnosis that reads public data only. |
| Failure | A run in which a deterministic safety metric crosses its configured threshold. |
| Counterfactual | A re-run of a scenario with exactly one factor changed and the same seed. |

## Functional requirements

### FR-01 Scenario execution (Phase 3)

The system shall execute driving scenarios in HighwayEnv from a declarative scenario
configuration.

- AC1: A scenario defined in a configuration file runs to completion from one command.
- AC2: Two runs with the same seed, configuration and dependency versions produce
  identical telemetry.
- AC3: An invalid scenario configuration is rejected before simulation starts, with an
  error naming the offending field.

### FR-02 Simulation-only controllers (Phase 3)

The system shall provide controllers that drive the ego vehicle in simulation.

- AC1: At least one longitudinal and one lateral controller run behind a common interface.
- AC2: Controller parameters are set in configuration, in SI units.
- AC3: Controller modules and documentation state that they are simulation-only.

### FR-03 Telemetry recording (Phase 6)

The system shall record time-stamped telemetry for every run.

- AC1: Every record conforms to a versioned Pydantic schema.
- AC2: Signals are sampled at a documented fixed frequency: the control rate. Only the
  last interval of a collision run may be shorter.
- AC3: The record covers the following:
  - timestamp;
  - ego and target positions and velocities;
  - true and observed relative distance and velocity;
  - requested and actual acceleration;
  - controller state;
  - AEB activation;
  - collisions and scenario events.
- AC4: The public result, the true-state trace and the signal trace are cross-checked;
  an inconsistent run is not recorded and is judged INVALID.
- AC5: The data dictionary lists the unit, definition, visibility tier and availability
  of every signal.
- AC6: Run metadata holds the seed, configuration and scenario hashes and the dependency
  versions.

### FR-04 Telemetry storage and query (Phase 7)

The system shall store telemetry as Parquet and query it with DuckDB.

- AC1: A recorded run read back from Parquet equals what was written.
- AC2: A query across several runs returns results without loading all runs into memory.
- AC3: Public data, true kinematics and fault labels are written to separate files.
- AC4: Every stored run has a manifest holding the seed, configuration hash, dependency
  versions and schema version.
- AC5 (added in Phase 7): every stored run records its run identifier, scenario hash,
  seed, controller name and hash, simulator name and version, and execution status.
- AC6 (added in Phase 7): dataset generation is reproducible from its recipe and seed
  (same run identifiers and dataset digest in two stores), resumes after an
  interruption, and never simulates a stored run key twice.
- AC7 (added in Phase 7): development, validation and held-out evaluation partitions
  are assigned by base scenario, so every variant, seed and paired intervention of a
  base scenario is in the same partition.

### FR-05 Deterministic safety metrics (Phase 6)

The system shall compute safety metrics and detect failures deterministically.

- AC1: These metrics are computed from true kinematics, each covered by tests with
  analytically derived values:
  - collision;
  - minimum bumper-to-bumper clearance;
  - minimum valid TTC;
  - minimum time headway;
  - brake response time;
  - maximum deceleration;
  - maximum jerk;
  - time below the critical TTC;
  - first violation time.
- AC2: The same run always produces the same metrics and failure verdicts.
- AC3: The safety package imports no ML and no LLM library and reads no fault label.
- AC4: A failed run yields a public failure signature with violation type, affected
  actor and event pattern. It contains no true distance or true relative speed.
- AC5: TTC is defined for non-closing, stationary and lateral cases, and clearance is
  measured bumper to bumper.
- AC6: Requirements and oracle settings are configurable, and every threshold is
  documented as a research assumption.
- AC7: A run is judged PASS, FAIL or INVALID. Missing values, short traces, zero time
  steps and invalid simulation results never produce PASS.

### FR-06 Fault injection (Phase 5; campaigns in Phase 7)

The system shall inject configurable synthetic faults into simulation runs.

- AC1: Nominal operation (F00), braking response delay (F01), distance observation bias
  (F02) and relative velocity observation delay (F03) are supported, each with a
  configurable severity and activation time.
- AC2: A fault's label and parameters are visible only to the simulation execution
  layer and the evaluator; an automated check lists the modules that may import them,
  and the public telemetry contains no fault information.
- AC3: A run with no fault configured is identical to a run made without the fault
  injection layer.
- AC4: Delay mechanisms use time-indexed buffers whose initialisation and reset are
  documented and tested.
- AC5: A component-level intervention restores nominal behaviour of a named component
  without revealing the fault configuration; restoring the faulty component reproduces
  the nominal run exactly.
- AC6: Each run records the true and the perceived observation and the commanded and
  the applied command, in ground truth.
- AC7: Paired nominal and faulty runs use the identical scenario and seed. A faulty run
  is never marked as failed because of its fault.
- AC8: Faults are documented as synthetic research constructs, with the observed
  behaviour of every sample configuration and every fault that did not behave as
  expected.
- AC9 (Phase 7): a campaign runner sweeps scenarios, seeds and faults into a stored
  dataset. Met by `autotrace-ai generate-dataset` ([datasets.md](datasets.md)).

### FR-07 Blind ML failure-pattern identification (Phase 8)

The system shall identify failure patterns from public data using machine learning.

- AC1: Feature extraction reads public data only; a test fails if a diagnosis module
  imports the fault or ground-truth packages. Met by the restricted feature set in
  `autotrace_ai.ml` and `tests/integration/test_boundary.py`; the simulator-assisted set in
  `ml.assisted` reads true kinematics, is not a diagnosis input, and never reads labels.
- AC2: The output is a ranked list of candidate failure mechanisms with scores, each
  labelled as a hypothesis. Met by `autotrace-ai diagnose`.
- AC3: Evaluation against ground truth runs as a separate step, on runs held out from
  training, and reports its metrics with the seed and configuration hash. Met by
  `autotrace-ai score-diagnosis` and `benchmarks/diagnosis_results.md`.

### FR-08 Counterfactual validation (Phase 9)

The system shall test a candidate failure mechanism by counterfactual simulation.

- AC1: A counterfactual run changes exactly one factor and reuses the original seed. A
  single component is only judged by such a run. Runs with two or all components restored
  test hypotheses about exactly those sets, and are optional.
- AC2: Each candidate receives a verdict of supported contributing factor, not
  supported, or inconclusive, from a documented deterministic rule.
- AC3: The verdict stores the identifiers of the runs it is based on.

Met by `autotrace-ai investigate`; the rule is in [counterfactual.md](counterfactual.md).

### FR-09 Scenario minimization (Phase 10)

The system shall reduce a failing scenario to a smaller scenario that still fails.

- AC1: The minimized scenario reproduces the same failure type as the original.
- AC2: Removing any single remaining element from the result makes the failure
  disappear, or the result is marked as not fully minimized with the reason.
- AC3: Minimization stops within a configured budget of simulation runs.

Met by `autotrace-ai minimize`; the rules are in [minimization.md](minimization.md).

### FR-10 Regression test generation (Phase 11)

The system shall generate a regression test from a minimized scenario.

- AC1: The generated artefact is a pytest test plus a scenario file.
- AC2: The generated test fails against the configuration that produced the failure and
  can be run with `uv run pytest` without manual edits.
- AC3: The test records the seed, configuration hash and originating run identifier.

Met by `autotrace-ai regression`, with one difference to AC1: the generated artefact is a JSON
definition that includes the scenario, and one data-driven test,
`tests/regression/test_regression_cases.py`, runs every definition. No Python is generated. See
[regression.md](regression.md).

### FR-11 Agentic orchestration (Phase 12)

The system shall orchestrate the diagnosis workflow as a LangGraph graph.

- AC1: The graph covers detection, diagnosis, counterfactual validation, minimization
  and test generation. Partly met: the agent reads regression results, but exporting a case
  stays a step for a person.
- AC2: The agent reaches simulation, metrics and ML only through typed tools; safety
  metrics and verdicts come from those tools and are never produced by the LLM.
- AC3: The agent has no tool that reads ground truth.
- AC4: The whole workflow runs without an LLM using a deterministic policy, so that
  tests and CI need no API key.

### FR-12 Dashboard (Phase 13)

The system shall present runs and findings in a Streamlit dashboard.

- AC1: A user can browse runs, view telemetry plots and read a diagnosis report.
- AC2: Every finding is shown with its status: hypothesis, supported contributing
  factor or inconclusive.
- AC3: The dashboard computes no safety metric or finding itself. It shows stored results and
  starts experiments of the existing engines only when the user asks. (Changed on 2026-12-31:
  until then it was to read stored results only.)
- AC4: Rerunning a page never starts an experiment twice. More than 5 simulations need approval.
- AC5: Injected faults and true distances of stored runs appear only on the separate evaluation
  page.

### FR-13 Diagnosis report (Phase 12)

The system shall produce a report for each diagnosed failure.

- AC1: The report lists the failure, the candidates, the counterfactual evidence, the
  verdicts and the regression test.
- AC2: Every number in the report is traceable to a stored run.

### FR-14 Domain schemas and interfaces (Phase 2)

The system shall define validated data models and software interfaces that all later
phases build on.

- AC1: Pydantic models exist for scenario, vehicle, traffic actor, scenario event,
  simulation, controller, fault, safety requirement, observation, action, telemetry
  sample, simulation result, failure signature and experiment metadata.
- AC2: Emergency braking, cut-in and stop-and-go scenarios can be expressed, each with a
  valid JSON example, and each scenario type has its own validation rule.
- AC3: Nominal operation and the three fault mechanisms of FR-06 can be configured.
- AC4: Validation rejects wrong units, out-of-range physical parameters, invalid
  durations, references to unknown actors and events outside the scenario, each shown
  by a negative test.
- AC5: Interfaces exist for the simulation backend, driving controller, observation
  processor, fault injector, telemetry recorder and safety metric evaluator, and none
  of them exposes a simulator-specific type.
- AC6: The scenario hash is deterministic: independent of key order, list order,
  number notation and operating system.
- AC7: Every model survives a JSON round trip unchanged.
- AC8: `docs/data_dictionary.md` documents every field with its unit and is checked
  against the models by a test.

### FR-15 HighwayEnv simulation backend (Phase 3)

The system shall execute scenarios in HighwayEnv through the `SimulationBackend` interface.

- AC1: Lane count, lane width, vehicle geometry, limits and initial states, and scripted
  speed and lane changes of a `ScenarioConfig` are reproduced in the simulator.
- AC2: Physics and control rates are taken from the scenario, and one backend step
  advances exactly one control period.
- AC3: Ego commands are continuous acceleration and steering, saturated at the vehicle limits.
- AC4: True position, speed, acceleration and collision status are read from the
  simulator's vehicle state, not from rewards.
- AC5: Runs are headless by default; RGB rendering is optional and does not change the run.
- AC6: Simulator failures raise an error; no substitute data is produced.
- AC7: `autotrace-ai simulate` runs a scenario from the command line.

### FR-16 ACC and AEB controller (Phase 4)

The system shall provide a simulation-only adaptive cruise controller with an
autonomous emergency braking supervisor as the system under test.

- AC1: The ACC uses the set speed, the perceived gap, the relative speed and a desired
  time headway; all parameters are configuration in SI units.
- AC2: AEB triggers on deterministic collision-risk conditions computed from the
  observation, and its command overrides the ACC.
- AC3: Acceleration, braking and jerk limits are applied; every exception is documented.
- AC4: The controller has explicit states (free driving, following, emergency braking,
  stopped) with defined transitions and reset behaviour.
- AC5: Telemetry records the requested acceleration, the final command, the active state
  and AEB activation for every control step.
- AC6: The controller reads only observations, never ground truth or scripted events;
  an automated check enforces this.
- AC7: A nominal configuration named `v1_clean` exists and its results are documented
  with the command that produced them.

### FR-17 Scenario builders and background traffic (Phase 5)

The system shall build the three scenario types from test parameters and support
optional background traffic.

- AC1: Builders exist for emergency braking, cut-in and stop-and-go. With default
  arguments they reproduce the example scenario files exactly.
- AC2: Actor behaviour is scheduled explicitly as events; actors do not react to the ego.
- AC3: Actors can be marked as background. Removing them and their events always leaves
  a valid scenario of the same type.
- AC4: A feasibility check rejects vehicles that start off the road, actors behind the
  ego in its lane, lane changes of near-stationary actors and predicted conflicts
  between scripted actors. Each rule has a negative test.
- AC5: Generated background traffic is deterministic for a given seed and uses no
  global random state.

## Non-functional requirements

### NFR-01 Reproducibility

- AC1: Every run is identified by its scenario hash, which covers the seed, and by its
  dependency versions.
- AC2: The configuration hash is the same on Windows and Linux for the same settings.
- AC3: Dependencies are locked in `uv.lock`.
- AC4: Reference simulation runs give bit-identical true-state traces on Windows and
  Linux (golden-run test in CI).

### NFR-02 Ground-truth isolation

- AC1: Ground truth and public data live in separate packages and separate files.
- AC2: An automated check fails the build if a blind component depends on ground truth.

### NFR-03 Deterministic safety logic

- AC1: Safety metrics and verdict rules contain no randomness and no LLM calls.

### NFR-04 Units

- AC1: Internal quantities are in SI units, and every field holding a physical quantity
  states its unit in its name. A test checks this for all schema models.

### NFR-05 Honest reporting

- AC1: Every published result names the command, seed and configuration hash behind it.
- AC2: Findings use the three-status vocabulary; the documents list known limitations.

### NFR-06 Code quality

- AC1: `uv run ruff check .`, `uv run ruff format --check .` and `uv run mypy` pass.
- AC2: `uv run pytest` passes.
- AC3: Public modules, classes and functions have docstrings.

### NFR-07 Modularity

- AC1: The package uses a src layout with one subpackage per responsibility.
- AC2: Dependencies between subpackages follow the direction given in
  [architecture.md](architecture.md).

### NFR-08 Continuous integration

- AC1: A GitHub Actions workflow runs lint, format check, type check and tests on every
  push and pull request.

### NFR-09 Licensing and data

- AC1: The project uses only open-source dependencies and data generated by its own
  simulations. It contains no proprietary automotive code or datasets.

### NFR-10 Portability

- AC1: The test suite passes on Windows and Linux with Python 3.11.
