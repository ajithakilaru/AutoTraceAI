"""Turning scenarios into editable tables and back. Validation is the schema's, not ours."""

import json
import math
from collections.abc import Iterable, Mapping
from typing import Any, Final

import pandas as pd
from pydantic import ValidationError

from autotrace_ai.scenarios.feasibility import check_feasibility
from autotrace_ai.schemas.base import EGO_ACTOR_ID, unit_of
from autotrace_ai.schemas.safety import SafetyMetric, metric_unit
from autotrace_ai.schemas.scenario import ControllerParameters, ScenarioConfig, VehicleConfig

VEHICLE_FIELDS: Final = tuple(VehicleConfig.model_fields)
EVENT_COLUMNS: Final = (
    "actor_id",
    "event_type",
    "start_time_s",
    "target_speed_mps",
    "acceleration_mps2",
    "target_lane_index",
    "duration_s",
)
_REQUIREMENT_COLUMNS: Final = ("requirement_id", "metric", "threshold", "description")


def _known(row: Mapping[Any, Any]) -> dict[str, Any]:
    """Return the filled cells of a table row. An empty cell is a missing value."""
    known = {}
    for name, value in row.items():
        if value is None or value is pd.NA or (isinstance(value, float) and math.isnan(value)):
            continue
        if isinstance(value, str) and not value.strip():
            continue
        known[str(name)] = value.item() if hasattr(value, "item") else value
    return known


def _records(table: pd.DataFrame) -> Iterable[dict[str, Any]]:
    return (row for row in map(_known, table.to_dict("records")) if row)


def vehicle_table(data: Mapping[str, Any]) -> pd.DataFrame:
    """Return the ego and every actor, one row each."""
    rows = [{"actor_id": EGO_ACTOR_ID, "background": False, **data["ego"]}]
    rows += [
        {"actor_id": a["actor_id"], "background": a["background"], **a["vehicle"]}
        for a in data["actors"]
    ]
    return pd.DataFrame(rows, columns=["actor_id", "background", *VEHICLE_FIELDS])


def event_table(data: Mapping[str, Any]) -> pd.DataFrame:
    """Return the scripted events. Cells that an event type does not use are empty."""
    table = pd.DataFrame(data["events"], columns=list(EVENT_COLUMNS))
    numbers = list(EVENT_COLUMNS[2:])
    table[numbers] = table[numbers].astype(float)
    return table


def requirement_table(data: Mapping[str, Any]) -> pd.DataFrame:
    """Return the safety requirements."""
    table = pd.DataFrame(data["safety_requirements"], columns=list(_REQUIREMENT_COLUMNS))
    table["threshold"] = table["threshold"].astype(float)
    return table


def parameter_table(data: Mapping[str, Any]) -> pd.DataFrame:
    """Return the numeric tuning of the controller with units and meaning."""
    return pd.DataFrame(
        [
            {
                "parameter": name,
                "value": float(value),
                "unit": unit_of(name) or "",
                "meaning": ControllerParameters.model_fields[name].description,
            }
            for name, value in data["controller"]["parameters"].items()
            if isinstance(value, (int, float)) and not isinstance(value, bool)
        ]
    )


def assemble(
    general: Mapping[str, Any],
    vehicles: pd.DataFrame,
    events: pd.DataFrame,
    requirements: pd.DataFrame,
    controller: Mapping[str, Any],
    parameters: pd.DataFrame,
) -> dict[str, Any]:
    """Return scenario data from the edited tables. It may be invalid.

    Args:
        general: Name, description, type, road and ``simulation``.
        vehicles: As from :func:`vehicle_table`.
        events: As from :func:`event_table`.
        requirements: As from :func:`requirement_table`.
        controller: The controller before editing, with the new set speed.
        parameters: As from :func:`parameter_table`.
    """
    data: dict[str, Any] = {"schema_version": 1, **general, "actors": [], "events": []}
    for row in _records(vehicles):
        vehicle = {name: row[name] for name in VEHICLE_FIELDS if name in row}
        actor_id = row.get("actor_id")
        if actor_id == EGO_ACTOR_ID:
            data["ego"] = vehicle
        else:
            actor = {"vehicle": vehicle, "background": bool(row.get("background", False))}
            data["actors"].append(actor if actor_id is None else {"actor_id": actor_id, **actor})
    data["events"] = list(_records(events))
    data["safety_requirements"] = []
    for row in _records(requirements):
        try:
            unit = metric_unit(SafetyMetric(str(row.get("metric"))))
        except ValueError:
            unit = None  # the schema names the unknown metric
        data["safety_requirements"].append({**row, "unit": None if unit is None else unit.value})
    tuned = {row["parameter"]: row["value"] for row in _records(parameters) if "value" in row}
    data["controller"] = {
        **controller,
        "parameters": {**controller["parameters"], **tuned},
    }
    return data


def validate(data: Any) -> tuple[ScenarioConfig | None, list[tuple[str, str]]]:
    """Validate scenario data with the schema and the feasibility rules.

    Returns:
        The scenario, or ``None`` if the schema rejects it, and every problem as a place and
        a message. A valid scenario with problems is not feasible and would not be simulated.
    """
    try:
        scenario = ScenarioConfig.model_validate(data)
    except ValidationError as exc:
        errors = exc.errors()
        places = [error["loc"] for error in errors]
        return None, [
            (
                " > ".join(str(part) for part in place) or "scenario",
                error["msg"].removeprefix("Value error, "),
            )
            for error, place in zip(errors, places, strict=True)
            # A list with an invalid item is also reported as too short; name the item only.
            if not any(len(p) > len(place) and p[: len(place)] == place for p in places)
        ]
    return scenario, [("feasibility", problem) for problem in check_feasibility(scenario)]


def parse(text: str) -> tuple[ScenarioConfig | None, list[tuple[str, str]]]:
    """Read and validate scenario JSON."""
    try:
        data = json.loads(text)
    except ValueError as exc:
        return None, [("file", f"This is not valid JSON: {exc}")]
    return validate(data)
