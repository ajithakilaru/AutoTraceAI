# Counterfactual investigation: demonstration

Produced by `uv run python examples/counterfactual_demo.py`. Every number comes from a simulation made by that script. Faults are synthetic research constructs and the controller is simulation-only.

Seed 42 in every scenario; investigation settings hash `bec85ecf13554b48`.

## Summary

The investigation did not know the column *Injected on*. *Supported* means that the repair removes this failure; it is not proof of a sole root cause.

| Case | Scenario | Injected on | Supported | Conclusion | Simulations |
|---|---|---|---|---|---:|
| Braking response delay, 1.5 s | emergency_braking | brake_actuation | brake_actuation | one_supported_factor | 5 |
| Distance observation bias, +8 m | stop_and_go | distance_sensing | distance_sensing | one_supported_factor | 5 |
| Relative velocity observation delay, 2 s | emergency_braking | relative_speed_sensing | relative_speed_sensing | one_supported_factor | 5 |
| Two faults, each repair is enough | emergency_braking | brake_actuation, relative_speed_sensing | brake_actuation; relative_speed_sensing | multiple_supported_factors | 5 |
| Two faults, only both repairs help | emergency_braking | brake_actuation, relative_speed_sensing | brake_actuation + relative_speed_sensing | joint_factors | 8 |
| No fault, demanding scenario | cut_in_close | nothing | scenario difficulty | scenario_difficulty | 5 |

## Rule-guided against random order

Simulations until the first supported factor, the reproduction included. The random strategy is the mean over 5 seeds. Three cases are too few to generalise from.

| Case | Rule-guided | Random (mean) |
|---|---:|---:|
| Braking response delay, 1.5 s | 2 | 3.6 |
| Distance observation bias, +8 m | 2 | 2.4 |
| Relative velocity observation delay, 2 s | 2 | 4.4 |

## Braking response delay, 1.5 s

Scenario `emergency_braking`, hash `ca79edaf5c32ff49cc4209ab51fa6923e74ed505de0365553a098f872838bffc`; investigation `inv-3ed3b336955b`; reproduced bit for bit: yes.

**One component is a supported contributing factor.**

| Hypothesis | About | Status | Why |
|---|---|---|---|
| h1 | brake_actuation | SUPPORTED | With the repair the run passes every requirement. |
| h2 | distance_sensing | NOT_SUPPORTED | The repair changes nothing: the telemetry is bit-identical. |
| h3 | relative_speed_sensing | NOT_SUPPORTED | The repair changes nothing: the telemetry is bit-identical. |
| h4 | scenario difficulty | NOT_SUPPORTED | With every component nominal the run passes. |

True safety metrics (added after the investigation):

| run | verdict | collision | min clearance | min TTC | min headway | max brake response | max deceleration | max jerk | time below critical TTC |
|---|---|---|---|---|---|---|---|---|---|
| original | FAIL | 9.55 s | 0.00 m | 0.00 s | 0.00 s | 1.80 s | 8.00 m/s^2 | 61.68 m/s^3 | 1.55 s |
| nothing (reproduction) | FAIL | 9.55 s | 0.00 m | 0.00 s | 0.00 s | 1.80 s | 8.00 m/s^2 | 61.68 m/s^3 | 1.55 s |
| repair brake_actuation | PASS | no | 32.61 m | 5.39 s | 1.83 s | 0.30 s | 8.00 m/s^2 | 65.73 m/s^3 | 0.00 s |
| repair distance_sensing | FAIL | 9.55 s | 0.00 m | 0.00 s | 0.00 s | 1.80 s | 8.00 m/s^2 | 61.68 m/s^3 | 1.55 s |
| repair relative_speed_sensing | FAIL | 9.55 s | 0.00 m | 0.00 s | 0.00 s | 1.80 s | 8.00 m/s^2 | 61.68 m/s^3 | 1.55 s |
| repair brake_actuation, distance_sensing, relative_speed_sensing | PASS | no | 32.61 m | 5.39 s | 1.83 s | 0.30 s | 8.00 m/s^2 | 65.73 m/s^3 | 0.00 s |

## Distance observation bias, +8 m

Scenario `stop_and_go`, hash `2ad1649d2a6b971cf16e2fd8a32fa5cbec7f1baee28e0dcb4556f98c07710d01`; investigation `inv-22a2c024d176`; reproduced bit for bit: yes.

**One component is a supported contributing factor.**

| Hypothesis | About | Status | Why |
|---|---|---|---|
| h1 | distance_sensing | SUPPORTED | With the repair the run passes every requirement. |
| h2 | brake_actuation | NOT_SUPPORTED | The repair changes nothing: the telemetry is bit-identical. |
| h3 | relative_speed_sensing | NOT_SUPPORTED | The repair changes nothing: the telemetry is bit-identical. |
| h4 | scenario difficulty | NOT_SUPPORTED | With every component nominal the run passes. |

True safety metrics (added after the investigation):

| run | verdict | collision | min clearance | min TTC | min headway | max brake response | max deceleration | max jerk | time below critical TTC |
|---|---|---|---|---|---|---|---|---|---|
| original | FAIL | 8.55 s | 0.00 m | 0.00 s | 0.00 s | 0.30 s | 2.35 m/s^2 | 2.50 m/s^3 | 1.95 s |
| nothing (reproduction) | FAIL | 8.55 s | 0.00 m | 0.00 s | 0.00 s | 0.30 s | 2.35 m/s^2 | 2.50 m/s^3 | 1.95 s |
| repair distance_sensing | PASS | no | 4.96 m | 2.93 s | 2.00 s | 0.60 s | 2.21 m/s^2 | 2.24 m/s^3 | 0.00 s |
| repair brake_actuation | FAIL | 8.55 s | 0.00 m | 0.00 s | 0.00 s | 0.30 s | 2.35 m/s^2 | 2.50 m/s^3 | 1.95 s |
| repair relative_speed_sensing | FAIL | 8.55 s | 0.00 m | 0.00 s | 0.00 s | 0.30 s | 2.35 m/s^2 | 2.50 m/s^3 | 1.95 s |
| repair brake_actuation, distance_sensing, relative_speed_sensing | PASS | no | 4.96 m | 2.93 s | 2.00 s | 0.60 s | 2.21 m/s^2 | 2.24 m/s^3 | 0.00 s |

## Relative velocity observation delay, 2 s

Scenario `emergency_braking`, hash `ca79edaf5c32ff49cc4209ab51fa6923e74ed505de0365553a098f872838bffc`; investigation `inv-8ede8de0e678`; reproduced bit for bit: yes.

**One component is a supported contributing factor.**

| Hypothesis | About | Status | Why |
|---|---|---|---|
| h1 | relative_speed_sensing | SUPPORTED | With the repair the run passes every requirement. |
| h2 | distance_sensing | NOT_SUPPORTED | The repair changes nothing: the telemetry is bit-identical. |
| h3 | brake_actuation | NOT_SUPPORTED | The repair changes nothing: the telemetry is bit-identical. |
| h4 | scenario difficulty | NOT_SUPPORTED | With every component nominal the run passes. |

True safety metrics (added after the investigation):

| run | verdict | collision | min clearance | min TTC | min headway | max brake response | max deceleration | max jerk | time below critical TTC |
|---|---|---|---|---|---|---|---|---|---|
| original | FAIL | 9.40 s | 0.00 m | 0.00 s | 0.00 s | 1.00 s | 8.00 m/s^2 | 45.00 m/s^3 | 1.40 s |
| nothing (reproduction) | FAIL | 9.40 s | 0.00 m | 0.00 s | 0.00 s | 1.00 s | 8.00 m/s^2 | 45.00 m/s^3 | 1.40 s |
| repair relative_speed_sensing | PASS | no | 32.61 m | 5.39 s | 1.83 s | 0.30 s | 8.00 m/s^2 | 65.73 m/s^3 | 0.00 s |
| repair distance_sensing | FAIL | 9.40 s | 0.00 m | 0.00 s | 0.00 s | 1.00 s | 8.00 m/s^2 | 45.00 m/s^3 | 1.40 s |
| repair brake_actuation | FAIL | 9.40 s | 0.00 m | 0.00 s | 0.00 s | 1.00 s | 8.00 m/s^2 | 45.00 m/s^3 | 1.40 s |
| repair brake_actuation, distance_sensing, relative_speed_sensing | PASS | no | 32.61 m | 5.39 s | 1.83 s | 0.30 s | 8.00 m/s^2 | 65.73 m/s^3 | 0.00 s |

## Two faults, each repair is enough

Scenario `emergency_braking`, hash `ca79edaf5c32ff49cc4209ab51fa6923e74ed505de0365553a098f872838bffc`; investigation `inv-cb566163ea1e`; reproduced bit for bit: yes.

**Several components are supported contributing factors. The result is ambiguous between them.**

| Hypothesis | About | Status | Why |
|---|---|---|---|
| h1 | brake_actuation | SUPPORTED | With the repair the run passes every requirement. |
| h2 | relative_speed_sensing | SUPPORTED | With the repair the run passes every requirement. |
| h3 | distance_sensing | NOT_SUPPORTED | The repair changes nothing: the telemetry is bit-identical. |
| h4 | scenario difficulty | NOT_SUPPORTED | With every component nominal the run passes. |

Left open:

- Repairing any one of brake_actuation, relative_speed_sensing removes the failure. The runs do not say which of them matters more; they may interact.

True safety metrics (added after the investigation):

| run | verdict | collision | min clearance | min TTC | min headway | max brake response | max deceleration | max jerk | time below critical TTC |
|---|---|---|---|---|---|---|---|---|---|
| original | FAIL | 9.55 s | 0.00 m | 0.00 s | 0.00 s | 1.80 s | 8.00 m/s^2 | 62.19 m/s^3 | 1.65 s |
| nothing (reproduction) | FAIL | 9.55 s | 0.00 m | 0.00 s | 0.00 s | 1.80 s | 8.00 m/s^2 | 62.19 m/s^3 | 1.65 s |
| repair brake_actuation | PASS | no | 18.83 m | 2.54 s | 1.72 s | 0.90 s | 8.00 m/s^2 | 64.74 m/s^3 | 0.00 s |
| repair relative_speed_sensing | PASS | no | 13.14 m | 1.89 s | 1.65 s | 1.10 s | 8.00 m/s^2 | 63.52 m/s^3 | 0.00 s |
| repair distance_sensing | FAIL | 9.55 s | 0.00 m | 0.00 s | 0.00 s | 1.80 s | 8.00 m/s^2 | 62.19 m/s^3 | 1.65 s |
| repair brake_actuation, distance_sensing, relative_speed_sensing | PASS | no | 32.61 m | 5.39 s | 1.83 s | 0.30 s | 8.00 m/s^2 | 65.73 m/s^3 | 0.00 s |

## Two faults, only both repairs help

Scenario `emergency_braking`, hash `ca79edaf5c32ff49cc4209ab51fa6923e74ed505de0365553a098f872838bffc`; investigation `inv-273c33e4d4e0`; reproduced bit for bit: yes.

**No single repair removes the failure, but repairing two components together does. Both are supported as joint contributing factors.**

| Hypothesis | About | Status | Why |
|---|---|---|---|
| h1 | brake_actuation | INCONCLUSIVE | The repair changes the run, but alone it does not improve the failure. |
| h2 | relative_speed_sensing | INCONCLUSIVE | The repair changes the run, but alone it does not improve the failure. |
| h3 | distance_sensing | NOT_SUPPORTED | The repair changes nothing: the telemetry is bit-identical. |
| h4 | scenario difficulty | NOT_SUPPORTED | With every component nominal the run passes. |
| h5 | brake_actuation + relative_speed_sensing | SUPPORTED | With the repair the run passes every requirement. |
| h6 | brake_actuation + distance_sensing | INCONCLUSIVE | The repair changes the run, but alone it does not improve the failure. |
| h7 | distance_sensing + relative_speed_sensing | INCONCLUSIVE | The repair changes the run, but alone it does not improve the failure. |

Left open:

- The repairs for h1, h2, h6, h7 change the run without removing the failure. Those components acted, and may contribute together with others.

True safety metrics (added after the investigation):

| run | verdict | collision | min clearance | min TTC | min headway | max brake response | max deceleration | max jerk | time below critical TTC |
|---|---|---|---|---|---|---|---|---|---|
| original | FAIL | 8.95 s | 0.00 m | 0.00 s | 0.00 s | 2.90 s | 3.25 m/s^2 | 3.33 m/s^3 | 1.25 s |
| nothing (reproduction) | FAIL | 8.95 s | 0.00 m | 0.00 s | 0.00 s | 2.90 s | 3.25 m/s^2 | 3.33 m/s^3 | 1.25 s |
| repair brake_actuation | FAIL | 9.40 s | 0.00 m | 0.00 s | 0.00 s | 1.00 s | 8.00 m/s^2 | 45.00 m/s^3 | 1.40 s |
| repair relative_speed_sensing | FAIL | 9.55 s | 0.00 m | 0.00 s | 0.00 s | 1.80 s | 8.00 m/s^2 | 61.68 m/s^3 | 1.55 s |
| repair distance_sensing | FAIL | 8.95 s | 0.00 m | 0.00 s | 0.00 s | 2.90 s | 3.25 m/s^2 | 3.33 m/s^3 | 1.25 s |
| repair brake_actuation, distance_sensing, relative_speed_sensing | PASS | no | 32.61 m | 5.39 s | 1.83 s | 0.30 s | 8.00 m/s^2 | 65.73 m/s^3 | 0.00 s |
| repair brake_actuation, relative_speed_sensing | PASS | no | 32.61 m | 5.39 s | 1.83 s | 0.30 s | 8.00 m/s^2 | 65.73 m/s^3 | 0.00 s |
| repair brake_actuation, distance_sensing | FAIL | 9.40 s | 0.00 m | 0.00 s | 0.00 s | 1.00 s | 8.00 m/s^2 | 45.00 m/s^3 | 1.40 s |
| repair distance_sensing, relative_speed_sensing | FAIL | 9.55 s | 0.00 m | 0.00 s | 0.00 s | 1.80 s | 8.00 m/s^2 | 61.68 m/s^3 | 1.55 s |

## No fault, demanding scenario

Scenario `cut_in_close`, hash `95ed1489cfe6f570b0d8d89be203e92d00e7c62ada9fc11dc9372c620f4c15f7`; investigation `inv-0c058917bfb8`; reproduced bit for bit: yes.

**The failure remains with every component nominal. No component malfunction is needed to explain it.**

| Hypothesis | About | Status | Why |
|---|---|---|---|
| h1 | relative_speed_sensing | NOT_SUPPORTED | The repair changes nothing: the telemetry is bit-identical. |
| h2 | brake_actuation | NOT_SUPPORTED | The repair changes nothing: the telemetry is bit-identical. |
| h3 | distance_sensing | NOT_SUPPORTED | The repair changes nothing: the telemetry is bit-identical. |
| h4 | scenario difficulty | SUPPORTED | With every component nominal the run fails identically. |

True safety metrics (added after the investigation):

| run | verdict | collision | min clearance | min TTC | min headway | max brake response | max deceleration | max jerk | time below critical TTC |
|---|---|---|---|---|---|---|---|---|---|
| original | FAIL | 6.05 s | 0.00 m | 0.00 s | 0.00 s | 0.40 s | 8.00 m/s^2 | 80.00 m/s^3 | 0.75 s |
| nothing (reproduction) | FAIL | 6.05 s | 0.00 m | 0.00 s | 0.00 s | 0.40 s | 8.00 m/s^2 | 80.00 m/s^3 | 0.75 s |
| repair relative_speed_sensing | FAIL | 6.05 s | 0.00 m | 0.00 s | 0.00 s | 0.40 s | 8.00 m/s^2 | 80.00 m/s^3 | 0.75 s |
| repair brake_actuation | FAIL | 6.05 s | 0.00 m | 0.00 s | 0.00 s | 0.40 s | 8.00 m/s^2 | 80.00 m/s^3 | 0.75 s |
| repair distance_sensing | FAIL | 6.05 s | 0.00 m | 0.00 s | 0.00 s | 0.40 s | 8.00 m/s^2 | 80.00 m/s^3 | 0.75 s |
| repair brake_actuation, distance_sensing, relative_speed_sensing | FAIL | 6.05 s | 0.00 m | 0.00 s | 0.00 s | 0.40 s | 8.00 m/s^2 | 80.00 m/s^3 | 0.75 s |
