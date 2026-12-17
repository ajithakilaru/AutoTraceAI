"""Scenario builders and feasibility checks. Public: no ground truth, no faults.

* :mod:`autotrace_ai.scenarios.builders`: emergency braking, cut-in and stop-and-go
  builders, background traffic.
* :mod:`autotrace_ai.scenarios.feasibility`: placement and scripted-traffic checks
  beyond schema validation.
"""

from autotrace_ai.scenarios.builders import (
    DEFAULT_STOP_AND_GO_CYCLES,
    StopAndGoCycle,
    background_traffic,
    cut_in,
    emergency_braking,
    stop_and_go,
    with_background,
)
from autotrace_ai.scenarios.feasibility import (
    ScenarioFeasibilityError,
    check_feasibility,
    predict_actor_motion,
    require_feasible,
)

__all__ = [
    "DEFAULT_STOP_AND_GO_CYCLES",
    "ScenarioFeasibilityError",
    "StopAndGoCycle",
    "background_traffic",
    "check_feasibility",
    "cut_in",
    "emergency_braking",
    "predict_actor_motion",
    "require_feasible",
    "stop_and_go",
    "with_background",
]
