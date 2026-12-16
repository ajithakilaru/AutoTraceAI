"""Minimal simulation smoke test: run one scenario headless and print the outcome.

Run from the repository root:

    uv run python examples/simulation_smoke.py

It uses the simulation-only test controller, injects no fault and computes no
safety metrics.
"""

from pathlib import Path

from autotrace_ai.schemas import load_scenario
from autotrace_ai.simulation.controllers import SimpleAdaptiveCruiseController
from autotrace_ai.simulation.highway_env_backend import HighwayEnvBackend
from autotrace_ai.simulation.observation import IdealLeadObservationProcessor
from autotrace_ai.simulation.runner import run_scenario

SCENARIO = Path(__file__).resolve().parents[1] / "configs" / "scenarios" / "emergency_braking.json"


def main() -> None:
    """Run the emergency braking scenario once and print a short summary."""
    scenario = load_scenario(SCENARIO)
    with HighwayEnvBackend() as backend:  # headless: no render mode, no display
        outcome = run_scenario(
            scenario,
            backend,
            SimpleAdaptiveCruiseController(),
            IdealLeadObservationProcessor(),
            run_id="smoke",
        )
    final = outcome.final_state
    print(f"{scenario.name}: {outcome.termination_reason.value} at {final.time_s:.2f} s")
    print(f"ego  : {final.ego.position_m:.2f} m, {final.ego.speed_mps:.2f} m/s")
    for actor in final.actors:
        print(f"{actor.actor_id:<5}: {actor.position_m:.2f} m, {actor.speed_mps:.2f} m/s")


if __name__ == "__main__":
    main()
