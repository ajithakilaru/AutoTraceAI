"""Easier versions of a scenario, to contrast component repairs with.

An environment change keeps the vehicle under test as it is and makes its task easier. A
failure that then disappears says nothing about a component, so the evidence rule never
counts such a run as support (see :func:`autotrace_ai.schemas.investigation.status_of`).
"""

from typing import Final

from autotrace_ai.schemas.intervention import EnvironmentChange, EnvironmentChangeKind
from autotrace_ai.schemas.scenario import (
    EMERGENCY_DECELERATION_MPS2,
    ScenarioConfig,
    ScenarioType,
)

_SPEED_CHANGE: Final = "speed_change"


def changed_scenario(scenario: ScenarioConfig, change: EnvironmentChange) -> ScenarioConfig:
    """Return a new, validated scenario with ``change`` applied. The input is not modified.

    The seed, the controller, the requirements and every other setting stay the same.
    Braking of an emergency-braking scenario is not scaled below the deceleration that
    defines this scenario type.

    Raises:
        ValueError: If the change alters nothing in this scenario, or the changed scenario
            is not valid.
    """
    changed = _apply(scenario, change)
    if changed.scenario_hash() == scenario.scenario_hash():
        raise ValueError("it alters nothing here")
    return changed


def _apply(scenario: ScenarioConfig, change: EnvironmentChange) -> ScenarioConfig:
    data = scenario.model_dump(mode="json")
    if change.kind is EnvironmentChangeKind.LARGER_INITIAL_GAP:
        assert change.gap_increase_m is not None  # guaranteed by EnvironmentChange
        for actor in data["actors"]:
            actor["vehicle"]["initial_position_m"] += change.gap_increase_m
        return ScenarioConfig.model_validate(data)
    assert change.braking_scale is not None
    floor_mps2 = (
        EMERGENCY_DECELERATION_MPS2
        if scenario.scenario_type is ScenarioType.EMERGENCY_BRAKING
        else 0.0
    )
    speed_mps = {actor.actor_id: actor.vehicle.initial_speed_mps for actor in scenario.actors}
    for event in data["events"]:  # stored in start-time order
        if event["event_type"] != _SPEED_CHANGE:
            continue
        rate_mps2 = event["acceleration_mps2"]
        if event["target_speed_mps"] < speed_mps[event["actor_id"]]:
            scaled_mps2 = max(rate_mps2 * change.braking_scale, floor_mps2)
            event["acceleration_mps2"] = min(rate_mps2, scaled_mps2)
        speed_mps[event["actor_id"]] = event["target_speed_mps"]
    return ScenarioConfig.model_validate(data)
