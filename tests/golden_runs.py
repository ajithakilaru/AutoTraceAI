"""Golden simulation runs: reference results that detect any change in simulated behaviour.

Each case runs one example scenario headless with one test controller and records the
exact true-state trace as SHA-256 digests (see ``RunOutcome.trace_digest``). The golden
test reruns every case and requires bit-identical results. CI runs it on Linux and
Windows against the same file, so it also checks that the two platforms agree.

The file changes only on purpose. If a change to the adapter, the scenarios or a
dependency (for example a HighwayEnv upgrade) changes the results, review why, then
regenerate and say so in the commit:

    uv run python -m tests.golden_runs
"""

import json
import platform
from dataclasses import dataclass
from importlib.metadata import version
from typing import Any, Literal

from autotrace_ai.control.controller import AccAebController
from autotrace_ai.interfaces.blind import DrivingController
from autotrace_ai.schemas import load_scenario
from autotrace_ai.simulation.controllers import ConstantAccelerationController
from autotrace_ai.simulation.highway_env_backend import HighwayEnvBackend
from autotrace_ai.simulation.observation import IdealLeadObservationProcessor
from autotrace_ai.simulation.runner import RunOutcome, run_scenario
from tests.conftest import REPO_ROOT, SCENARIO_DIR, SCENARIO_NAMES

GOLDEN_FILE = REPO_ROOT / "tests" / "golden" / "simulation_runs.json"

ControllerName = Literal["acc_aeb", "constant"]

# Packages whose numerics determine the trace; recorded to explain a mismatch.
RECORDED_PACKAGES = ("highway-env", "gymnasium", "numpy")


@dataclass(frozen=True)
class GoldenCase:
    """One scenario run with one test controller."""

    scenario: str
    controller: ControllerName

    @property
    def case_id(self) -> str:
        """Stable identifier, e.g. ``cut_in/acc_aeb``."""
        return f"{self.scenario}/{self.controller}"


CASES = tuple(
    GoldenCase(scenario, controller)
    for scenario in SCENARIO_NAMES
    for controller in ("acc_aeb", "constant")
)


def _controller(name: ControllerName) -> DrivingController:
    if name == "constant":
        return ConstantAccelerationController(0.0)
    return AccAebController()


def run_case(case: GoldenCase) -> RunOutcome:
    """Run ``case`` headless and return its outcome."""
    scenario = load_scenario(SCENARIO_DIR / f"{case.scenario}.json")
    with HighwayEnvBackend() as backend:
        return run_scenario(
            scenario,
            backend,
            _controller(case.controller),
            IdealLeadObservationProcessor(),
            run_id=f"golden-{case.scenario}-{case.controller}",
        )


def record(case: GoldenCase, outcome: RunOutcome) -> dict[str, Any]:
    """Return the golden record of one run."""
    scenario = load_scenario(SCENARIO_DIR / f"{case.scenario}.json")
    final = outcome.final_state
    return {
        "case": case.case_id,
        "scenario_hash": scenario.scenario_hash(),
        "seed": scenario.simulation.seed,
        "termination": outcome.termination_reason.value,
        "collision_time_s": outcome.collision_time_s,
        "recorded_states": len(outcome.trace.samples),
        "final_ego_position_m": final.ego.position_m,
        "final_ego_speed_mps": final.ego.speed_mps,
        "trace_digest": outcome.trace_digest,
        "step_digests": [digest[:16] for digest in outcome.step_digests()],
    }


def environment() -> dict[str, str]:
    """Return the platform and package versions the results were produced with."""
    return {
        "platform": f"{platform.system()} {platform.machine()}",
        "python": platform.python_version(),
        **{package: version(package) for package in RECORDED_PACKAGES},
    }


def load_golden() -> dict[str, Any]:
    """Return the stored golden file."""
    data: dict[str, Any] = json.loads(GOLDEN_FILE.read_text(encoding="utf-8"))
    return data


def main() -> None:
    """Rerun every case and rewrite the golden file."""
    runs = [record(case, run_case(case)) for case in CASES]
    data = {"generated_with": environment(), "runs": runs}
    GOLDEN_FILE.parent.mkdir(parents=True, exist_ok=True)
    GOLDEN_FILE.write_text(json.dumps(data, indent=2) + "\n", encoding="utf-8", newline="\n")
    for run in runs:
        print(f"{run['case']:<28} {run['termination']:<10} {run['trace_digest']}")
    print(f"wrote {GOLDEN_FILE.relative_to(REPO_ROOT).as_posix()}")


if __name__ == "__main__":
    main()
