"""Shared fixtures and helpers for the test suite."""

import copy
import json
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[1]
SCENARIO_DIR = REPO_ROOT / "configs" / "scenarios"
FAULT_DIR = REPO_ROOT / "configs" / "faults"

SCENARIO_NAMES = ["emergency_braking", "cut_in", "stop_and_go"]
FAULT_NAMES = [
    "nominal",
    "braking_response_delay",
    "distance_observation_bias",
    "relative_velocity_observation_delay",
]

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
