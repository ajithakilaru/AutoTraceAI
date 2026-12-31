# Fault injection and paired experiments

AutoTrace AI injects **synthetic faults** into simulation runs, so that failures with a
known mechanism exist for diagnosis to find. The faults are research constructs: simple,
parametric perturbations of one signal path each. They are not models of real component
failures, their magnitudes are not taken from field data, and nothing here says how a
real vehicle would fail.

Code: `autotrace_ai.faults` (execution layer, private) and `autotrace_ai.schemas.intervention`
(public). Scenario builders and background traffic are described in
[simulation.md](simulation.md#scenario-builders-and-feasibility).

## Where the faults act

```mermaid
flowchart LR
    world["true state<br/>(backend)"] --> sensor["ideal sensor"]
    sensor -->|true observation| F02F03["F02 distance bias<br/>F03 relative-speed delay"]
    F02F03 -->|perceived observation| ctrl["ACC/AEB controller<br/>(blind)"]
    ctrl -->|commanded action| F01["F01 brake delay"]
    F01 -->|applied action| world
```

One control step at time `t_k`:

```
true_k      = sensor.observe(world_k)
perceived_k = injector.apply_to_observation(true_k, t_k)
command_k   = controller.act(perceived_k)
applied_k   = injector.apply_to_action(command_k, t_k)
world_k+1   = backend.step(applied_k)
```

The controller receives only `perceived_k`. It holds no reference to the injector, and
the injector's fault configuration is never passed to it.

## Who can see a fault

| Data | Where | Visible to |
|---|---|---|
| Fault configuration (`FaultConfig`), experiment label (`ExperimentGroundTruth`) | `ground_truth.faults` | the execution layer (`faults`, `interfaces.execution`, `cli compare`) and, later, the benchmark evaluator |
| True and delivered signals (`SignalTrace`) | `ground_truth.reference` | execution loop, safety oracle, evaluation |
| Perceived observation, command, controller status (`TelemetrySample`) | public | everyone, including blind diagnosis |
| Component interventions (`Intervention`) | public | everyone; names components, never faults |

`tests/integration/test_boundary.py` checks this in three ways:

- Blind packages (`schemas`, `scenarios`, `control`, `diagnosis`, `counterfactual`, ...)
  import neither `ground_truth` nor `faults`.
- Importing the public packages in a fresh interpreter loads neither.
- Only the modules listed in `FAULT_READERS` import fault labels at all.

`tests/integration/test_fault_integration.py` checks that a faulty run's public telemetry contains
no fault, bias, delay, true or applied value.

## Mechanisms

| Code | `fault_type` | Component | Severity | Range | Signal changed |
|---|---|---|---|---|---|
| F00 | `nominal` | none | none | none | nothing |
| F01 | `braking_response_delay` | `brake_actuation` | `delay_s` | (0, 2] s | braking part of the applied acceleration |
| F02 | `distance_observation_bias` | `distance_sensing` | `bias_m` | [−20, 20] m, not 0 | perceived gap to the lead |
| F03 | `relative_velocity_observation_delay` | `relative_speed_sensing` | `delay_s` | (0, 2] s | perceived relative speed of the lead |

Every mechanism is inactive before `activation_time_s` (default 0). A dataset run has at
most one fault; an investigation can also inject one per component at once
(`faults/composite.py`). Each fault has a constant severity from its activation on. The mapping
from fault to component (`FAULT_COMPONENT`) is private to the execution layer.

### F01 braking response delay

The commanded acceleration `a_c(t)` is split into a drive part and a brake part:

```
drive(t)   = max(a_c(t), 0)          reaches the vehicle at once
brake(t)   = min(a_c(t), 0)          passes through a delay line of delay_s
a_applied  = drive(t) + brake_delivered(t)
```

When braking starts, the throttle is released at once and the vehicle coasts until the
brake arrives `delay_s` later. When braking ends, the released brake keeps acting for
`delay_s`. Steering is not affected. This applies to every braking command, the AEB's
included.

### F02 distance observation bias

```
d_perceived = clip(d_true + bias_m, 0 m, 500 m)     while a lead is detected
```

Positive bias makes the lead look farther away. The clip keeps the value inside the
observation schema. Detection is unchanged: the bias neither creates nor hides a lead.
The relative speed is not affected.

### F03 relative velocity observation delay

```
dv_perceived(t) = dv_true delivered by a delay line of delay_s
```

The gap and the ego speed stay current. The delay line holds one *track*:

- When the lead is lost, the line is emptied.
- On reacquisition a new track starts, and its first measurement is delivered at once
  and held until delayed values arrive.
- If a different vehicle becomes the lead without a gap in detection, for example by
  cutting in, the track continues. For `delay_s` the controller then sees the previous
  lead's relative speed.

## Delay buffers: initialisation and reset

F01 and F03 use `faults.buffers.DelayLine`, a time-indexed FIFO. For a delay `d` that
starts at activation time `t_a`:

| Rule | Behaviour |
|---|---|
| Arrival | A value pushed at time `s` arrives at `s` if `s < t_a`, else at `s + d`. |
| Read | Reading at `t` returns the newest value that has arrived by `t`. |
| Rounding | A delay that is not a multiple of the control period rounds up to the next control step (sample and hold). 0.25 s behaves like 0.3 s at 10 Hz. |
| Activation | At `t_a` the output holds the last value pushed before `t_a` until the first delayed value arrives at `t_a + d`. The delivered value never goes back in time. |
| Initialisation | If nothing has arrived yet, which happens only when `t_a` is at or before the first push, the oldest value is delivered, as if the channel had carried it before the run started. |
| Reset | `reset()` empties the line; it then delivers nothing until a value is pushed. The injector resets every buffer in `reset(fault, scenario, intervention)`, so consecutive runs share no state. |
| Memory | Values that can no longer be delivered are dropped: at most one delay's worth is kept. |
| Order | Push times must increase strictly and read times must not decrease; otherwise `ValueError`. |

Tests: `tests/unit/test_fault_buffers.py` covers each rule, and `tests/unit/test_fault_injector.py`
covers each mechanism with hand-written inputs.

## Component interventions

A counterfactual investigation (Phase 9) must be able to ask "what happens if the
distance sensing is ideal?" without reading the hidden fault configuration. For this
purpose `Intervention(restore_nominal=(Component.DISTANCE_SENSING, ...))` is a public
request. The execution layer disables any configured mechanism on a restored component
for the whole run and does not tell the requester whether one was configured.

- Restoring the faulty component makes the run bit-identical to the nominal run (tested
  for F01, F02 and F03).
- Restoring other components leaves the faulty run bit-identical (tested).
- Restoring a component that was not faulty changes nothing, so the requester learns
  something about a component only through the outcome of the run, the way a
  counterfactual test should.
- The hidden label records the intervention (`ExperimentGroundTruth.intervention`).

Try it with `autotrace-ai compare ... --restore distance_sensing`. `autotrace-ai investigate`
uses it to test hypotheses; see [counterfactual.md](counterfactual.md).

## Recorded signals

| Signal | Public telemetry (`TelemetrySample`) | Ground truth (`SignalSample`) |
|---|---|---|
| Observation the controller received | `observation` | `perceived_observation` |
| Fault-free observation (true gap and relative speed) | none | `true_observation` |
| Command the controller issued | `action` | `commanded_action` |
| Command that reached the vehicle | none | `applied_action` |
| Measured ego motion | `ego` | (true kinematics in `GroundTruthTrace`) |

`RunOutcome.signals` is a `SignalTrace` aligned by `step_index` with the telemetry and
the true-state trace. It is kept apart from `GroundTruthTrace`, so the trace digests of
the golden runs did not change.

## Paired runs

`faults.experiment.run_pair(scenario, fault, backend, nominal_run_id=..., fault_run_id=...)`
runs the same scenario object twice: once with F00 and once with the fault. Both runs
therefore have an identical base scenario, scenario hash and seed. Each run gets a fresh
controller, sensor and injector. The scenario is immutable and is not modified.

Run identifiers are supplied by the caller and must be opaque. They must not name the
fault or say which run of a pair is nominal, and must not be derived from the
experiment hash: that hash could be recomputed for candidate faults and compared.

`compare(pair)` reports what each run did: termination, smallest true gap, first AEB
activation, final ego speed, largest perception and actuation errors, and the first
time the signals and the vehicle states differed. It makes no safety verdict.

## A fault is not a failure

- **No fault run is marked as failed.** `ExperimentGroundTruth` records which fault was
  configured, never an outcome. Whether a safety requirement was violated is decided
  separately by the deterministic safety oracle (Phase 6), from true kinematics alone;
  see [safety_metrics.md](safety_metrics.md).
- **Fault activation and requirement violation are separate.** F02 with −8 m is active
  from 0 s in stop-and-go, and the run keeps a *larger* gap than the nominal run.
- **Runs can fail without a fault.** `configs/scenarios/cut_in_close.json` collides at
  6.05 s with F00: a vehicle at 15 m/s cuts in 60 m ahead of the ego at 25 m/s, and
  even AEB from 5.6 s cannot stop in time.

## Observed behaviour

All runs: HighwayEnv 1.12.2, controller `v1_clean`, seed 42, Windows, measured from the
true trace. These are observations, not safety verdicts. Each row is checked exactly by
`tests/integration/test_fault_integration.py::test_sample_configuration_outcome`.

### Sample configurations

Fault files in `configs/faults/`:

| File | Fault |
|---|---|
| `nominal.json` | F00 |
| `braking_response_delay.json` | F01, 0.6 s |
| `braking_response_delay_severe.json` | F01, 1.5 s |
| `braking_response_delay_late_onset.json` | F01, 1.5 s from 4.0 s |
| `distance_observation_bias.json` | F02, +8 m |
| `distance_observation_bias_mild.json` | F02, +4 m |
| `distance_observation_bias_conservative.json` | F02, −8 m |
| `relative_velocity_observation_delay.json` | F03, 0.8 s |
| `relative_velocity_observation_delay_severe.json` | F03, 2.0 s |

Fault run of each pair (`autotrace-ai compare configs/scenarios/<scenario>.json --fault configs/faults/<fault>.json`):

| Scenario | Fault | Outcome | Min true gap | First AEB | Nominal min gap |
|---|---|---|---|---|---|
| emergency_braking | F00 | completed | 32.61 m | 6.0 s | 32.61 m |
| cut_in | F00 | completed | 20.05 m | none | 20.05 m |
| stop_and_go | F00 | completed | 4.96 m | none | 4.96 m |
| emergency_braking_traffic | F00 | completed | 32.61 m | 6.0 s | 32.61 m |
| cut_in_traffic | F00 | completed | 20.05 m | none | 20.05 m |
| cut_in_close | F00 | **collision at 6.05 s** | 0.10 m | 5.6 s | 0.10 m |
| emergency_braking | F01 1.5 s (`_severe`) | **collision at 9.55 s** | 0 | 5.9 s | 32.61 m |
| emergency_braking | F01 1.5 s from 4 s (`_late_onset`) | **collision at 9.60 s** | 0 | 5.8 s | 32.61 m |
| emergency_braking | F03 2.0 s (`_severe`) | **collision at 9.40 s** | 0 | 8.5 s | 32.61 m |
| emergency_braking_traffic | F03 2.0 s (`_severe`) | **collision at 9.40 s** | 0 | 8.5 s | 32.61 m |
| stop_and_go | F02 +8 m | **collision at 8.55 s** | 0 | none | 4.96 m |
| emergency_braking | F01 0.6 s | completed | 19.08 m | 5.8 s | 32.61 m |
| emergency_braking | F02 +8 m | completed | 23.49 m | 6.2 s | 32.61 m |
| emergency_braking | F03 0.8 s | completed | 21.55 m | 6.3 s | 32.61 m |
| stop_and_go | F02 +4 m (`_mild`) | completed | 0.96 m | none | 4.96 m |
| stop_and_go | F03 0.8 s | completed | 4.31 m | none | 4.96 m |
| cut_in | F01 0.6 s | completed | 18.25 m | none | 20.05 m |
| stop_and_go | F02 −8 m (`_conservative`) | completed | 12.96 m | none | 4.96 m |
| stop_and_go | F01 0.6 s | completed | 5.44 m | none | 4.96 m |
| cut_in | F03 0.8 s | completed | 20.05 m | none | 20.05 m |
| cut_in | F02 +8 m | completed | 20.05 m | none | 20.05 m |

The mild F02 run stays at 0.96 m, below the 1 m threshold of SR-003 in that scenario,
without a collision. The safety oracle (Phase 6) judges it FAIL on SR-003 alone; see
[safety_metrics.md](safety_metrics.md#measured-results).

When the fault first had an effect (`compare`'s "first effect" line):

- **Faults active from 0 s:** F02 changes the perceived signal at 0.0 s. F01 and F03
  change the signals at 0.1 s, the first step with a history to delay.
- **Late-onset F01 (from 4.0 s):** between activation at 4.0 s and 5.1 s the
  controller commands no braking, so nothing differs until 5.1 s.
- **cut_in:** F02 and F03 change the signals at 5.6–5.7 s, when the lead appears, but
  the vehicle states only from 7.4 s (F02 +8 m) and 7.9 s (F03).

### Severity sweep

Produced by `uv run python examples/fault_severity_sweep.py`:

| Scenario | Fault | Termination | Min true gap (m) | First AEB (s) |
|---|---|---|---|---|
| emergency_braking | F00 nominal | completed | 32.61 | 6.0 |
| emergency_braking | F01 0.3 s | completed | 25.80 | 5.9 |
| emergency_braking | F01 0.6 s | completed | 19.08 | 5.8 |
| emergency_braking | F01 1 s | completed | 7.31 | 5.8 |
| emergency_braking | F01 1.5 s | collision at 9.55 s | 0.00 | 5.9 |
| emergency_braking | F02 −8 m | completed | 36.97 | 6.2 |
| emergency_braking | F02 +4 m | completed | 27.46 | 6.1 |
| emergency_braking | F02 +8 m | completed | 23.49 | 6.2 |
| emergency_braking | F02 +15 m | completed | 18.65 | 6.3 |
| emergency_braking | F02 +20 m | completed | 12.60 | 6.5 |
| emergency_braking | F03 0.4 s | completed | 29.90 | 6.0 |
| emergency_braking | F03 0.8 s | completed | 21.55 | 6.3 |
| emergency_braking | F03 1.5 s | completed | 2.15 | 7.2 |
| emergency_braking | F03 2 s | collision at 9.40 s | 0.00 | 8.5 |
| cut_in | F00 nominal | completed | 20.05 | - |
| cut_in | F01 0.3 s | completed | 19.15 | - |
| cut_in | F01 0.6 s | completed | 18.25 | - |
| cut_in | F01 1 s | completed | 17.02 | - |
| cut_in | F01 1.5 s | completed | 14.69 | - |
| cut_in | F02 −8 m | completed | 20.05 | - |
| cut_in | F02 +4 m | completed | 20.05 | - |
| cut_in | F02 +8 m | completed | 20.05 | - |
| cut_in | F02 +15 m | completed | 20.03 | - |
| cut_in | F02 +20 m | completed | 16.32 | - |
| cut_in | F03 0.4 s | completed | 20.05 | - |
| cut_in | F03 0.8 s | completed | 20.05 | - |
| cut_in | F03 1.5 s | completed | 20.05 | - |
| cut_in | F03 2 s | completed | 20.05 | - |
| stop_and_go | F00 nominal | completed | 4.96 | - |
| stop_and_go | F01 0.3 s | completed | 5.16 | - |
| stop_and_go | F01 0.6 s | completed | 5.44 | - |
| stop_and_go | F01 1 s | completed | 5.51 | - |
| stop_and_go | F01 1.5 s | completed | 2.70 | 6.8 |
| stop_and_go | F02 −8 m | completed | 12.96 | - |
| stop_and_go | F02 +4 m | completed | 0.96 | - |
| stop_and_go | F02 +8 m | collision at 8.55 s | 0.00 | - |
| stop_and_go | F02 +15 m | collision at 6.80 s | 0.00 | - |
| stop_and_go | F02 +20 m | collision at 6.15 s | 0.00 | - |
| stop_and_go | F03 0.4 s | completed | 4.64 | - |
| stop_and_go | F03 0.8 s | completed | 4.31 | - |
| stop_and_go | F03 1.5 s | completed | 3.46 | - |
| stop_and_go | F03 2 s | completed | 2.91 | - |

### Faults that do not produce the expected outcome

The expectation before running was that each fault with a positive severity reduces the
smallest true gap, more so at higher severity. Where it did not:

1. **F01 in stop_and_go, 0.3 to 1.0 s: the smallest gap grows** (5.16, 5.44, 5.51 m
   against 4.96 m nominal). Only 1.5 s reduces it (2.70 m, with AEB at 6.8 s).

   Explanation read from the recorded signals (plot below), not tested by a
   counterfactual run:
   - The ego never stops in this scenario; its lowest speed is about 0.5 m/s.
   - While the brake is delayed the gap closes a little faster, and the controller
     answers with harder braking (down to about −2.4 m/s² against −2.2 m/s²).
   - The delayed brake release then keeps the ego braking after the controller has let
     go, so the ego slows further before each restart of the lead.
   - Net effect: the gap is slightly smaller while braking starts, and larger at the
     moment of closest approach.
2. **F03 in cut_in has no effect on the smallest gap at any delay up to 2 s, and F02
   none up to +8 m.**
   - The smallest gap, 20.05 m at 7.1 s, is set by the geometry of the cut-in.
   - The perceived signals first differ at 5.6–5.7 s, but the vehicle states differ only
     from 7.4 s (F02 +8 m) and 7.9 s (F03), after the minimum.
   - Larger biases matter later in the run: +20 m gives 16.32 m at 14.9 s while
     following.
3. **F02 up to +20 m causes no collision in emergency_braking.** The AEB still triggers,
   at most 0.5 s later (6.5 s), and its needed-deceleration rule compensates. In
   stop_and_go, by contrast, +8 m collides **without the AEB ever triggering**:
   - the AEB reads the same biased distance as the ACC;
   - when the true gap reaches zero, the AEB still perceives about 8 m;
   - nothing in the controller checks the distance independently.
4. **F01 makes the AEB trigger earlier, not later** (5.8–5.9 s against 6.0 s). The ACC's
   own braking arrives late, so the gap closes faster and the AEB's thresholds are
   reached sooner. Its emergency brake is delayed in turn, which is what causes the
   collision at 1.5 s.
5. **Negative F02 bias improves the margin** (36.97 m and 12.96 m against 32.61 m and
   4.96 m). This is the expected direction for a lead that looks closer. It is listed
   because it is an active fault that makes a run safer, not less safe.

### Plots

Nominal run in blue, fault run in orange. Speeds and gaps are true values; the dashed
lines are what the faulty controller perceived and commanded. The grey band marks AEB
activity in the fault run.

![F01 1.5 s in emergency braking: the brake arrives 1.5 s after the AEB commands it](images/faults/F01_emergency_braking.png)

![F02 +8 m in stop-and-go: the controller follows 8 m too close and collides without AEB](images/faults/F02_stop_and_go.png)

![F03 2.0 s in emergency braking: the closing speed is seen 2 s late and the AEB triggers at 8.5 s](images/faults/F03_emergency_braking.png)

![F01 0.6 s in stop-and-go: the smallest gap grows to 5.44 m](images/faults/F01_stop_and_go.png)

## Reproduce

```bash
uv run autotrace-ai compare configs/scenarios/emergency_braking.json \
    --fault configs/faults/braking_response_delay_severe.json \
    --plot docs/images/faults/F01_emergency_braking.png
uv run autotrace-ai compare configs/scenarios/stop_and_go.json \
    --fault configs/faults/distance_observation_bias.json \
    --plot docs/images/faults/F02_stop_and_go.png
uv run autotrace-ai compare configs/scenarios/emergency_braking.json \
    --fault configs/faults/relative_velocity_observation_delay_severe.json \
    --plot docs/images/faults/F03_emergency_braking.png
uv run autotrace-ai compare configs/scenarios/stop_and_go.json \
    --fault configs/faults/braking_response_delay.json \
    --plot docs/images/faults/F01_stop_and_go.png
uv run autotrace-ai compare configs/scenarios/stop_and_go.json \
    --fault configs/faults/distance_observation_bias.json --restore distance_sensing
uv run python examples/fault_severity_sweep.py
uv run python examples/paired_fault_run.py
```

## Limitations

- **Synthetic and parametric.** Three hand-chosen mechanisms with constant severity.
  There are no intermittent, drifting, combined or noise-like faults, and no fault of
  the ego's own odometry or of lead detection.
- **One signal path each.** F01 delays braking only, F02 biases the gap only, F03
  delays the relative speed only.
- **Shared perception path.** ACC and AEB read the same perceived observation, so an
  observation fault affects both. This is a property of the controller under test.
- **Sample-and-hold timing.** Delays are resolved at the control period (0.1 s).
  Sub-period delays round up.
- **Single runs per configuration.** The scenarios are deterministic. The sample
  configurations above are single runs. Since Phase 7, synthetic datasets sample
  scenario parameters and fault severities; see [datasets.md](datasets.md).
