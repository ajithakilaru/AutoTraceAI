"""Severity sweep: every synthetic fault at several severities on the example scenarios.

Run from the repository root (about 30 s):

    uv run python examples/fault_severity_sweep.py

For each scenario it runs the nominal case once and then each fault severity with the
same scenario and seed, and prints one Markdown table row per run: termination, the
smallest true gap to the lead and the first AEB activation. These are observations read
from ground truth, not safety verdicts. The faults are synthetic research constructs.
The numbers in ``docs/faults.md`` were produced by this script.
"""

from collections.abc import Sequence
from pathlib import Path

from autotrace_ai.faults.experiment import ObservedBehaviour, observe, run_experiment
from autotrace_ai.ground_truth import ExperimentSpec, FaultConfig, FaultType
from autotrace_ai.schemas import load_scenario
from autotrace_ai.simulation.highway_env_backend import HighwayEnvBackend

SCENARIO_DIR = Path(__file__).resolve().parents[1] / "configs" / "scenarios"
SCENARIOS = ("emergency_braking", "cut_in", "stop_and_go")
SEVERITIES: dict[FaultType, tuple[float, ...]] = {
    FaultType.BRAKING_RESPONSE_DELAY: (0.3, 0.6, 1.0, 1.5),
    FaultType.DISTANCE_OBSERVATION_BIAS: (-8.0, 4.0, 8.0, 15.0, 20.0),
    FaultType.RELATIVE_VELOCITY_OBSERVATION_DELAY: (0.4, 0.8, 1.5, 2.0),
}


def fault_config(fault_type: FaultType, severity: float) -> FaultConfig:
    """Return the fault of ``fault_type`` with ``severity`` as its delay or bias."""
    if fault_type is FaultType.DISTANCE_OBSERVATION_BIAS:
        return FaultConfig(fault_type=fault_type, bias_m=severity)
    return FaultConfig(fault_type=fault_type, delay_s=severity)


def row(scenario: str, label: str, observed: ObservedBehaviour) -> str:
    """Return one Markdown table row."""
    ending = (
        f"collision at {observed.collision_time_s:.2f} s"
        if observed.collision_time_s is not None
        else "completed"
    )
    gap = "-" if observed.min_true_gap_m is None else f"{observed.min_true_gap_m:.2f}"
    aeb = "-" if observed.aeb_first_time_s is None else f"{observed.aeb_first_time_s:.1f}"
    return f"| {scenario} | {label} | {ending} | {gap} | {aeb} |"


def sweep(
    scenarios: Sequence[str] = SCENARIOS,
    severities: dict[FaultType, tuple[float, ...]] = SEVERITIES,
) -> list[str]:
    """Run the sweep and return the table rows, header first."""
    rows = [
        "| Scenario | Fault | Termination | Min true gap (m) | First AEB (s) |",
        "|---|---|---|---|---|",
    ]
    with HighwayEnvBackend() as backend:
        for name in scenarios:
            scenario = load_scenario(SCENARIO_DIR / f"{name}.json")
            runs = [("F00 nominal", FaultConfig(fault_type=FaultType.NOMINAL))]
            for fault_type, values in severities.items():
                bias = fault_type is FaultType.DISTANCE_OBSERVATION_BIAS
                runs.extend(
                    (
                        f"{fault_type.code} {value:+g} m"
                        if bias
                        else f"{fault_type.code} {value:g} s",
                        fault_config(fault_type, value),
                    )
                    for value in values
                )
            for index, (label, fault) in enumerate(runs):
                spec = ExperimentSpec(scenario=scenario, fault=fault)
                run = run_experiment(spec, backend, run_id=f"sweep-{name}-{index:02d}")
                rows.append(row(name, label, observe(run)))
    return rows


def main() -> None:
    """Print the full sweep as a Markdown table."""
    print("\n".join(sweep()))


if __name__ == "__main__":
    main()
