"""Paired fault experiment: one scenario, the same seed, nominal and with a synthetic fault.

Run from the repository root:

    uv run python examples/paired_fault_run.py

It builds the stop-and-go scenario with the scenario builder, runs it nominally and with
F02 (distance observation bias, +8 m), then repeats the fault run with the distance
sensing restored to nominal, as a later counterfactual investigation would. Everything
printed is execution-side ground truth; a blind diagnosis would see only the public
telemetry. The fault is a synthetic research construct.
"""

from pathlib import Path

from autotrace_ai.faults.experiment import compare, run_experiment, run_pair
from autotrace_ai.ground_truth import ExperimentSpec, FaultConfig, FaultType
from autotrace_ai.scenarios import stop_and_go
from autotrace_ai.schemas import Component, ControllerParameters, Intervention, load_json
from autotrace_ai.simulation.highway_env_backend import HighwayEnvBackend

V1_CLEAN = Path(__file__).resolve().parents[1] / "configs" / "controllers" / "v1_clean.json"


def main() -> None:
    """Run the pair and the counterfactual run, and print what each did."""
    scenario = stop_and_go(load_json(V1_CLEAN, ControllerParameters))
    fault = FaultConfig(fault_type=FaultType.DISTANCE_OBSERVATION_BIAS, bias_m=8.0)
    with HighwayEnvBackend() as backend:
        pair = run_pair(scenario, fault, backend, nominal_run_id="ex-1", fault_run_id="ex-2")
        restored = run_experiment(
            ExperimentSpec(scenario=scenario, fault=fault),
            backend,
            run_id="ex-3",
            intervention=Intervention(restore_nominal=(Component.DISTANCE_SENSING,)),
        )
    comparison = compare(pair)
    for label, observed in (("nominal", comparison.nominal), ("F02 +8 m", comparison.faulty)):
        ending = (
            f"collision at {observed.collision_time_s:.2f} s"
            if observed.collision_time_s is not None
            else "completed"
        )
        print(f"{label:<9}: {ending}, min true gap {observed.min_true_gap_m:.2f} m")
    same = restored.outcome.trace_digest == pair.nominal.outcome.trace_digest
    print(f"restored : distance sensing nominal again; identical to the nominal run: {same}")


if __name__ == "__main__":
    main()
