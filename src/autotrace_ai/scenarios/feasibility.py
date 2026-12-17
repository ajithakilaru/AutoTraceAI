"""Feasibility checks for scenarios, beyond the schema validation.

``ScenarioConfig`` validation checks each value and the static consistency of a
scenario. The checks here look at what the scripted traffic will do over time, so they
predict the actors' motion first. They are separate from the schema because they cost
a simulation-like loop and because a scenario can be valid yet still unsuitable for a
test, for example when two scripted actors would drive into each other.

The prediction repeats what the simulation backend does with a scripted actor: at every
physics step the latest started speed change sets the acceleration, limited to its rate
and landing exactly on its target, then position and speed are integrated with explicit
Euler steps and the speed is floored at zero. Lateral motion is not predicted; during a
lane change the actor occupies both lanes. Because a lane-changing actor moves slightly
slower along the road than predicted, conflicts are checked with a distance margin.

The ego is not predicted: its motion depends on the controller under test, and a
collision of the ego is a possible test outcome, not an infeasible scenario.
"""

import math
from dataclasses import dataclass
from typing import Final

from autotrace_ai.schemas.base import EGO_ACTOR_ID
from autotrace_ai.schemas.scenario import (
    LaneChangeEvent,
    ScenarioConfig,
    SpeedChangeEvent,
    TrafficActorConfig,
)

MIN_LANE_CHANGE_SPEED_MPS: Final = 0.5
"""Slowest speed at which a scripted actor can steer, as in the simulation backend."""

DEFAULT_MIN_ACTOR_GAP_M: Final = 1.0
"""Smallest predicted bumper-to-bumper gap between two scripted actors in one lane."""

_TIME_TOLERANCE_S: Final = 1e-9


class ScenarioFeasibilityError(ValueError):
    """Raised when a valid scenario cannot be executed as intended."""

    def __init__(self, scenario_name: str, problems: tuple[str, ...]) -> None:
        self.problems = problems
        listed = "; ".join(problems)
        super().__init__(f"scenario '{scenario_name}' is not feasible: {listed}")


@dataclass(frozen=True)
class PredictedMotion:
    """Predicted longitudinal motion of one scripted actor at every physics step."""

    actor_id: str
    times_s: tuple[float, ...]
    positions_m: tuple[float, ...]
    speeds_mps: tuple[float, ...]
    lanes: tuple[frozenset[int], ...]
    """Lanes occupied at each step; two during a lane change."""


def predict_actor_motion(scenario: ScenarioConfig, actor: TrafficActorConfig) -> PredictedMotion:
    """Predict where ``actor`` will be at every physics step of ``scenario``."""
    simulation = scenario.simulation
    dt = simulation.time_step_s
    frames = round(simulation.duration_s / dt)
    own = [event for event in scenario.events if event.actor_id == actor.actor_id]
    speed_events = [event for event in own if isinstance(event, SpeedChangeEvent)]
    lane_events = [event for event in own if isinstance(event, LaneChangeEvent)]

    position_m = actor.vehicle.initial_position_m
    speed_mps = actor.vehicle.initial_speed_mps
    times: list[float] = []
    positions: list[float] = []
    speeds: list[float] = []
    lanes: list[frozenset[int]] = []
    for frame in range(frames + 1):
        time_s = frame * dt
        times.append(time_s)
        positions.append(position_m)
        speeds.append(speed_mps)
        lanes.append(_lanes_at(time_s, actor.vehicle.initial_lane_index, lane_events))
        started = [e for e in speed_events if e.start_time_s <= time_s + _TIME_TOLERANCE_S]
        acceleration_mps2 = 0.0
        if started:
            event = started[-1]
            needed_mps2 = (event.target_speed_mps - speed_mps) / dt
            limit = event.acceleration_mps2
            acceleration_mps2 = min(limit, max(-limit, needed_mps2))
        position_m += speed_mps * dt
        speed_mps = max(0.0, speed_mps + acceleration_mps2 * dt)
    return PredictedMotion(
        actor_id=actor.actor_id,
        times_s=tuple(times),
        positions_m=tuple(positions),
        speeds_mps=tuple(speeds),
        lanes=tuple(lanes),
    )


def _lanes_at(time_s: float, initial_lane: int, events: list[LaneChangeEvent]) -> frozenset[int]:
    lane = initial_lane
    for event in events:  # sorted by start time
        if event.start_time_s > time_s + _TIME_TOLERANCE_S:
            break
        if time_s < event.start_time_s + event.duration_s - _TIME_TOLERANCE_S:
            return frozenset({lane, event.target_lane_index})
        lane = event.target_lane_index
    return frozenset({lane})


def check_feasibility(
    scenario: ScenarioConfig, *, min_actor_gap_m: float = DEFAULT_MIN_ACTOR_GAP_M
) -> tuple[str, ...]:
    """Return every feasibility problem of ``scenario``; empty if there is none.

    Checks:

    * every vehicle starts entirely on the road (its rear is at or after 0 m);
    * no traffic actor starts in the ego lane behind the ego, because the controller
      does not observe rearward and scripted actors do not react;
    * a lane change happens only while the actor moves at 0.5 m/s or more, the slowest
      speed at which the backend steers scripted actors;
    * two scripted actors sharing a lane keep at least ``min_actor_gap_m`` between them
      for the whole scenario, so that traffic does not collide with itself.

    Raises:
        ValueError: If ``min_actor_gap_m`` is negative or not finite.
    """
    if not (math.isfinite(min_actor_gap_m) and min_actor_gap_m >= 0.0):
        raise ValueError("min_actor_gap_m must be non-negative and finite")
    problems: list[str] = []
    ego = scenario.ego
    vehicles = [(EGO_ACTOR_ID, ego), *((a.actor_id, a.vehicle) for a in scenario.actors)]
    for vehicle_id, vehicle in vehicles:
        if vehicle.initial_position_m - vehicle.length_m / 2 < 0.0:
            problems.append(f"'{vehicle_id}' starts partly before the start of the road")
    for actor in scenario.actors:
        vehicle = actor.vehicle
        if (
            vehicle.initial_lane_index == ego.initial_lane_index
            and vehicle.initial_position_m < ego.initial_position_m
        ):
            problems.append(f"'{actor.actor_id}' starts behind the ego in the ego lane")

    motions = [predict_actor_motion(scenario, actor) for actor in scenario.actors]
    problems.extend(_lane_change_speed_problems(scenario, motions))
    lengths = {actor.actor_id: actor.vehicle.length_m for actor in scenario.actors}
    for index, first in enumerate(motions):
        for second in motions[index + 1 :]:
            problem = _first_conflict(first, second, lengths, min_actor_gap_m)
            if problem is not None:
                problems.append(problem)
    return tuple(problems)


def require_feasible(
    scenario: ScenarioConfig, *, min_actor_gap_m: float = DEFAULT_MIN_ACTOR_GAP_M
) -> ScenarioConfig:
    """Return ``scenario`` unchanged if it is feasible.

    Raises:
        ScenarioFeasibilityError: Listing every problem found by :func:`check_feasibility`.
    """
    problems = check_feasibility(scenario, min_actor_gap_m=min_actor_gap_m)
    if problems:
        raise ScenarioFeasibilityError(scenario.name, problems)
    return scenario


def _lane_change_speed_problems(
    scenario: ScenarioConfig, motions: list[PredictedMotion]
) -> list[str]:
    by_id = {motion.actor_id: motion for motion in motions}
    problems: list[str] = []
    for event in scenario.events:
        if not isinstance(event, LaneChangeEvent):
            continue
        motion = by_id[event.actor_id]
        end_s = event.start_time_s + event.duration_s
        slowest = min(
            speed
            for time_s, speed in zip(motion.times_s, motion.speeds_mps, strict=True)
            if event.start_time_s - _TIME_TOLERANCE_S <= time_s <= end_s + _TIME_TOLERANCE_S
        )
        if slowest < MIN_LANE_CHANGE_SPEED_MPS:
            problems.append(
                f"'{event.actor_id}' changes lane at {event.start_time_s:g} s while "
                f"slower than {MIN_LANE_CHANGE_SPEED_MPS} m/s"
            )
    return problems


def _first_conflict(
    first: PredictedMotion,
    second: PredictedMotion,
    lengths_m: dict[str, float],
    min_gap_m: float,
) -> str | None:
    """Return a description of the first time two actors come too close in one lane."""
    clearance_m = (lengths_m[first.actor_id] + lengths_m[second.actor_id]) / 2 + min_gap_m
    for index, time_s in enumerate(first.times_s):
        if not first.lanes[index] & second.lanes[index]:
            continue
        distance_m = abs(first.positions_m[index] - second.positions_m[index])
        if distance_m < clearance_m:
            gap_m = distance_m - (clearance_m - min_gap_m)
            return (
                f"'{first.actor_id}' and '{second.actor_id}' are predicted to come within "
                f"{max(gap_m, 0.0):.2f} m of each other in one lane at {time_s:g} s "
                f"(minimum {min_gap_m:g} m)"
            )
    return None
