"""Shared fixtures and helpers for the test suite."""

import copy
import json
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[1]
SCENARIO_DIR = REPO_ROOT / "configs" / "scenarios"
FAULT_DIR = REPO_ROOT / "configs" / "faults"

SCENARIO_NAMES = ["emergency_braking", "cut_in", "stop_and_go"]
TRAFFIC_SCENARIO_NAMES = ["emergency_braking_traffic", "cut_in_traffic"]
"""Example scenarios with background traffic, built with the scenario builders."""
NOMINAL_FAILURE_SCENARIO_NAMES = ["cut_in_close"]
"""Example scenarios in which the nominal controller collides, without any fault."""
MINIMIZATION_SCENARIO_NAMES = ["stop_and_go_traffic", "cut_in_dense_traffic"]
"""Scenarios with much optional traffic, for the scenario minimization."""
ALL_SCENARIO_NAMES = (
    SCENARIO_NAMES
    + TRAFFIC_SCENARIO_NAMES
    + NOMINAL_FAILURE_SCENARIO_NAMES
    + MINIMIZATION_SCENARIO_NAMES
)

FAULT_NAMES = [
    "nominal",
    "braking_response_delay",
    "distance_observation_bias",
    "relative_velocity_observation_delay",
]
"""One example per fault type; each file is named after its fault type."""
FAULT_VARIANT_NAMES = [
    "braking_response_delay_severe",
    "braking_response_delay_late_onset",
    "distance_observation_bias_mild",
    "distance_observation_bias_conservative",
    "relative_velocity_observation_delay_severe",
]
"""Further sample severities and activation times."""

JsonDict = dict[str, Any]


def scenario_dict(name: str) -> JsonDict:
    """Return an example scenario as a fresh, mutable dictionary."""
    data: JsonDict = json.loads((SCENARIO_DIR / f"{name}.json").read_text(encoding="utf-8"))
    return data


def set_path(data: JsonDict, path: tuple[str | int, ...], value: Any) -> JsonDict:
    """Return a deep copy of ``data`` with the item at ``path`` replaced by ``value``."""
    result = copy.deepcopy(data)
    target: Any = result
    for key in path[:-1]:
        target = target[key]
    target[path[-1]] = value
    return result
