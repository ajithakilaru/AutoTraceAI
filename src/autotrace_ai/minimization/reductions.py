"""The reduction rules: which elements a scenario has, and the scenario without some of them.

Elements and their identifiers:

* ``actor:<id>``: a traffic actor. Its events and settings go with it.
* ``event:<actor>:<type>@<start>``: a scripted event. Later events of the actor that become
  impossible (a lane change from a lane it is no longer in) or empty (a change to the speed
  it already has) go with it.
* ``config:lane_<k>``: the lane with index ``k``. Every lane further left goes with it.
* ``config:<setting>``: an optional setting; removing it restores the schema default.
* ``config:trailing_time``: simulated time after the failure, as far as no event needs it.

A candidate is always built from the original scenario and the full set of removed elements,
so the order of the removals does not matter. The ego, the controller, the requirements, the
seed and the time steps are never changed.
"""

import math
from collections.abc import Collection, Mapping
from dataclasses import dataclass
from typing import Any, Final

from pydantic import ValidationError

from autotrace_ai.scenarios.feasibility import check_feasibility
from autotrace_ai.schemas.minimization import (
    TRAILING_TIME,
    FailureCriterion,
    nondefault_settings,
)
from autotrace_ai.schemas.scenario import (
    AnyScenarioEvent,
    ScenarioConfig,
    VehicleConfig,
)

_LANE: Final = "config:lane_"
_LANE_WIDTH: Final = "config:lane_width_m"


class InvalidCandidateError(ValueError):
    """The requested simplification does not give a scenario that may be executed."""


def event_element(event: AnyScenarioEvent) -> str:
    """Return the identifier of an event of the original scenario."""
    return f"event:{event.actor_id}:{event.event_type}@{event.start_time_s!r}"


def protected_elements(scenario: ScenarioConfig, criterion: FailureCriterion) -> tuple[str, ...]:
    """Return the elements that must stay.

    These are every principal actor, because the scenario type is defined by them, the actor
    involved in the failure even if it is background traffic, and the event that triggered
    the failure. The simulator does not let actors react to each other, so no actor depends
    on another beyond that.
    """
    actors = {a.actor_id for a in scenario.actors if not a.background}
    if criterion.affected_actor_id is not None:
        actors.add(criterion.affected_actor_id)
    elements = {f"actor:{actor_id}" for actor_id in actors}
    trigger = criterion.trigger
    if trigger is not None:
        started = [
            e
            for e in scenario.events
            if e.actor_id == trigger.actor_id
            and e.event_type == trigger.event_type
            and e.start_time_s <= trigger.time_s + 1e-9
        ]
        elements.add(event_element(started[-1]))
    return tuple(sorted(elements))


def reducible_elements(scenario: ScenarioConfig, protected: Collection[str]) -> tuple[str, ...]:
    """Return every element of the original scenario that a rule may remove."""
    elements = [
        *(f"actor:{a.actor_id}" for a in scenario.actors),
        *(event_element(e) for e in scenario.events),
        *(f"{_LANE}{k}" for k in range(1, scenario.lane_count)),
        *nondefault_settings(scenario),
        TRAILING_TIME,
    ]
    return tuple(e for e in elements if e not in protected)


@dataclass(frozen=True)
class Candidate:
    """A valid, feasible simplification.

    Attributes:
        scenario: The simplified scenario.
        removed: Every element that is gone, those that had to go with others included.
    """

    scenario: ScenarioConfig
    removed: frozenset[str]


def build(
    original: ScenarioConfig,
    removed: Collection[str],
    numbers: Mapping[tuple[str, str], float],
    protected: Collection[str],
    failure_horizon_s: float,
) -> Candidate:
    """Return ``original`` without ``removed`` and with the given numbers replaced.

    Args:
        original: The scenario before any simplification.
        removed: Elements to remove.
        numbers: New values by element (an actor or event) and field name.
        protected: Elements that must not go, not even as a dependency.
        failure_horizon_s: Time that must stay simulated.

    Raises:
        InvalidCandidateError: If a protected element would go, or the result is not a valid
            and feasible scenario. Such a candidate must not be executed.
    """
    gone = set(removed)
    data = original.model_dump(mode="json")

    actors: list[dict[str, Any]] = []
    for actor in data["actors"]:
        element = f"actor:{actor['actor_id']}"
        if element in gone:
            gone |= {
                e for e in nondefault_settings(original) if e.startswith(f"config:{element[6:]}.")
            }
            continue
        vehicle = actor["vehicle"]
        for name in vehicle:
            if f"config:{actor['actor_id']}.{name}" in gone:
                vehicle[name] = VehicleConfig.model_fields[name].default
            vehicle[name] = numbers.get((element, name), vehicle[name])
        actors.append(actor)
    data["actors"] = actors

    pending = []
    for model, event in zip(original.events, data["events"], strict=True):
        element = event_element(model)
        if element not in gone:
            for name in event:
                event[name] = numbers.get((element, name), event[name])
            pending.append((element, event))
    pending.sort(key=lambda item: item[1]["start_time_s"])
    data["events"], dependents = _possible_events(actors, pending)
    gone |= dependents

    lanes = [k for k in range(1, original.lane_count) if f"{_LANE}{k}" in gone]
    if lanes:
        gone |= {f"{_LANE}{k}" for k in range(min(lanes), original.lane_count)}
        data["lane_count"] = min(lanes)
    if _LANE_WIDTH in gone:
        data["lane_width_m"] = ScenarioConfig.model_fields["lane_width_m"].default
    if TRAILING_TIME in gone:
        data["simulation"]["duration_s"] = _shortened_s(original, data["events"], failure_horizon_s)

    lost = sorted(gone & set(protected))
    if lost:
        raise InvalidCandidateError(f"it would remove the protected {', '.join(lost)}")
    try:
        scenario = ScenarioConfig.model_validate(data)
    except ValidationError as exc:
        message = str(exc.errors()[0]["msg"]).removeprefix("Value error, ")
        raise InvalidCandidateError(f"not a valid scenario: {message}") from exc
    problems = check_feasibility(scenario)
    if problems:
        raise InvalidCandidateError(f"not feasible: {'; '.join(problems)}")
    return Candidate(scenario, frozenset(gone))


def _possible_events(
    actors: list[dict[str, Any]], events: list[tuple[str, dict[str, Any]]]
) -> tuple[list[dict[str, Any]], set[str]]:
    """Return the events that still make sense, and the elements of those that do not."""
    speed = {a["actor_id"]: a["vehicle"]["initial_speed_mps"] for a in actors}
    lane = {a["actor_id"]: a["vehicle"]["initial_lane_index"] for a in actors}
    kept: list[dict[str, Any]] = []
    dropped: set[str] = set()
    for element, event in events:
        actor_id = event["actor_id"]
        if actor_id not in speed:
            possible = False
        elif event["event_type"] == "speed_change":
            possible = event["target_speed_mps"] != speed[actor_id]
            speed[actor_id] = event["target_speed_mps"]
        else:
            possible = abs(event["target_lane_index"] - lane[actor_id]) == 1
            if possible:
                lane[actor_id] = event["target_lane_index"]
        if possible:
            kept.append(event)
        else:
            dropped.add(element)
    return kept, dropped


def _shortened_s(
    original: ScenarioConfig, events: list[dict[str, Any]], failure_horizon_s: float
) -> float:
    """Return the shortest duration that covers the failure and every event."""
    period_s = original.simulation.control_period_s
    ends_s = [
        e["start_time_s"] + (e["duration_s"] if e["event_type"] == "lane_change" else period_s)
        for e in events
    ]
    return whole_periods_s(max(failure_horizon_s, *ends_s, period_s), original)


def whole_periods_s(time_s: float, scenario: ScenarioConfig) -> float:
    """Round up to a whole number of control periods, at most the scenario's duration."""
    period_s = scenario.simulation.control_period_s
    rounded_s = round(math.ceil(time_s / period_s - 1e-6) * period_s, 9)
    return min(rounded_s, scenario.simulation.duration_s)
