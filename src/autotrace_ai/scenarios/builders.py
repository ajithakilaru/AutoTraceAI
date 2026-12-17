"""Builders for the three scenario types, with optional background traffic.

Each builder turns a handful of test parameters into a validated, feasible
:class:`~autotrace_ai.schemas.ScenarioConfig`. With default arguments the builders
reproduce the example files in ``configs/scenarios/`` exactly (same scenario hash); a
test checks this. Distances are bumper-to-bumper gaps and the ego always starts at
``EGO_START_POSITION_M`` in lane 0.

Every actor's behaviour is scheduled explicitly as speed and lane change events. No
actor reacts to the ego, and nothing about a run is random unless a caller asks for
seeded background traffic.

A builder never adds a fault. Faults are configured separately and hidden from the
scenario, which stays the same for the nominal and the faulty run of a pair.
"""

import itertools
import random
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any, Final

from autotrace_ai.scenarios.feasibility import require_feasible
from autotrace_ai.schemas.base import MAX_SPEED_MPS
from autotrace_ai.schemas.safety import SafetyMetric, SafetyRequirement, Unit
from autotrace_ai.schemas.scenario import (
    AnyScenarioEvent,
    ControllerConfig,
    ControllerParameters,
    ScenarioConfig,
    ScenarioType,
    TrafficActorConfig,
    VehicleConfig,
)

EGO_START_POSITION_M: Final = 10.0
"""Initial position of the ego centre along the road."""

VEHICLE_LENGTH_M: Final = 5.0
"""Length of every vehicle the builders create (the ``VehicleConfig`` default)."""

TIME_STEP_S: Final = 0.05
"""Physics step of built scenarios (20 Hz)."""

CONTROL_PERIOD_S: Final = 0.1
"""Control period of built scenarios (10 Hz)."""

NO_COLLISION: Final = SafetyRequirement(
    requirement_id="SR-001",
    description="The ego shall not collide with any vehicle.",
    metric=SafetyMetric.NO_COLLISION,
)
MIN_TTC_1_5_S: Final = SafetyRequirement(
    requirement_id="SR-002",
    description="Time-to-collision shall stay at or above 1.5 s.",
    metric=SafetyMetric.MIN_TIME_TO_COLLISION,
    threshold=1.5,
    unit=Unit.SECOND,
)
MIN_HEADWAY_0_6_S: Final = SafetyRequirement(
    requirement_id="SR-004",
    description="Time headway shall stay at or above 0.6 s.",
    metric=SafetyMetric.MIN_TIME_HEADWAY,
    threshold=0.6,
    unit=Unit.SECOND,
)


def min_distance_requirement(threshold_m: float) -> SafetyRequirement:
    """Return requirement SR-003: the gap to the lead stays at or above ``threshold_m``."""
    return SafetyRequirement(
        requirement_id="SR-003",
        description=f"The gap to the lead vehicle shall stay at or above {threshold_m:g} m.",
        metric=SafetyMetric.MIN_DISTANCE,
        threshold=threshold_m,
        unit=Unit.METRE,
    )


def _ahead_of_ego_m(gap_m: float) -> float:
    """Centre position of a vehicle whose rear is ``gap_m`` ahead of the ego's front."""
    return EGO_START_POSITION_M + VEHICLE_LENGTH_M + gap_m


def _vehicle(position_m: float, lane: int, speed_mps: float) -> dict[str, Any]:
    return {
        "initial_position_m": position_m,
        "initial_lane_index": lane,
        "initial_speed_mps": speed_mps,
    }


def _assemble(
    *,
    name: str,
    description: str,
    scenario_type: ScenarioType,
    lane_count: int,
    ego_speed_mps: float,
    actors: list[dict[str, Any]],
    events: list[dict[str, Any]],
    duration_s: float,
    seed: int,
    controller: ControllerConfig,
    requirements: Sequence[SafetyRequirement],
    background: Sequence[TrafficActorConfig],
    background_events: Sequence[AnyScenarioEvent],
) -> ScenarioConfig:
    background_actors = [
        actor.model_copy(update={"background": True}).model_dump(mode="json")
        for actor in background
    ]
    scenario = ScenarioConfig.model_validate(
        {
            "name": name,
            "description": description,
            "scenario_type": scenario_type,
            "lane_count": lane_count,
            "ego": _vehicle(EGO_START_POSITION_M, 0, ego_speed_mps),
            "actors": [*actors, *background_actors],
            "events": [*events, *(event.model_dump(mode="json") for event in background_events)],
            "simulation": {
                "duration_s": duration_s,
                "time_step_s": TIME_STEP_S,
                "control_period_s": CONTROL_PERIOD_S,
                "seed": seed,
            },
            "controller": controller.model_dump(mode="json"),
            "safety_requirements": [r.model_dump(mode="json") for r in requirements],
        }
    )
    return require_feasible(scenario)


def emergency_braking(
    parameters: ControllerParameters,
    *,
    ego_speed_mps: float = 30.0,
    lead_speed_mps: float = 30.0,
    initial_gap_m: float = 55.0,
    braking_start_s: float = 5.0,
    lead_deceleration_mps2: float = 8.0,
    final_lead_speed_mps: float = 0.0,
    set_speed_mps: float = 30.0,
    lane_count: int = 2,
    duration_s: float = 20.0,
    seed: int = 42,
    name: str = "emergency_braking_highway",
    background: Sequence[TrafficActorConfig] = (),
    background_events: Sequence[AnyScenarioEvent] = (),
) -> ScenarioConfig:
    """Build an emergency braking scenario: the lead ahead in the ego lane brakes hard.

    Args:
        parameters: Controller tuning, for example ``v1_clean``.
        ego_speed_mps: Initial ego speed.
        lead_speed_mps: Initial lead speed.
        initial_gap_m: Initial bumper-to-bumper gap from ego to lead.
        braking_start_s: Time at which the lead starts braking.
        lead_deceleration_mps2: Braking rate of the lead, a magnitude; at least 4 m/s².
        final_lead_speed_mps: Speed at which the lead stops braking; 0 for a standstill.
        set_speed_mps: Controller set speed.
        lane_count: Number of lanes; the ego and the lead are in lane 0.
        duration_s: Scenario duration.
        seed: Simulation seed.
        name: Scenario label.
        background: Optional background actors; marked as background.
        background_events: Scheduled events of the background actors.

    Raises:
        pydantic.ValidationError: If the parameters give an invalid scenario.
        ScenarioFeasibilityError: If the scenario is valid but not feasible.
    """
    description = (
        f"The lead vehicle brakes to "
        f"{'a standstill' if final_lead_speed_mps == 0 else f'{final_lead_speed_mps:g} m/s'} "
        f"at {lead_deceleration_mps2:g} m/s² while the ego follows at {ego_speed_mps:g} m/s."
    )
    return _assemble(
        name=name,
        description=description,
        scenario_type=ScenarioType.EMERGENCY_BRAKING,
        lane_count=lane_count,
        ego_speed_mps=ego_speed_mps,
        actors=[
            {
                "actor_id": "lead",
                "vehicle": _vehicle(_ahead_of_ego_m(initial_gap_m), 0, lead_speed_mps),
            }
        ],
        events=[
            {
                "event_type": "speed_change",
                "actor_id": "lead",
                "start_time_s": braking_start_s,
                "target_speed_mps": final_lead_speed_mps,
                "acceleration_mps2": lead_deceleration_mps2,
            }
        ],
        duration_s=duration_s,
        seed=seed,
        controller=ControllerConfig(desired_speed_mps=set_speed_mps, parameters=parameters),
        requirements=(NO_COLLISION, MIN_TTC_1_5_S, min_distance_requirement(2.0)),
        background=background,
        background_events=background_events,
    )


def cut_in(
    parameters: ControllerParameters,
    *,
    ego_speed_mps: float = 25.0,
    cut_in_speed_mps: float = 22.0,
    initial_gap_m: float = 40.0,
    lane_change_start_s: float = 4.0,
    lane_change_duration_s: float = 3.0,
    slow_down_start_s: float | None = 8.0,
    final_cut_in_speed_mps: float = 18.0,
    slow_down_rate_mps2: float = 2.0,
    set_speed_mps: float = 25.0,
    lane_count: int = 2,
    duration_s: float = 20.0,
    seed: int = 42,
    name: str = "cut_in_highway",
    background: Sequence[TrafficActorConfig] = (),
    background_events: Sequence[AnyScenarioEvent] = (),
) -> ScenarioConfig:
    """Build a cut-in scenario: a vehicle in lane 1 changes into the ego lane ahead.

    Args:
        parameters: Controller tuning, for example ``v1_clean``.
        ego_speed_mps: Initial ego speed.
        cut_in_speed_mps: Initial speed of the cutting-in vehicle.
        initial_gap_m: Initial longitudinal bumper-to-bumper gap from the ego's front
            to the rear of the cutting-in vehicle, measured along the road.
        lane_change_start_s: Time at which the lane change starts.
        lane_change_duration_s: Duration of the lane change.
        slow_down_start_s: Time at which the vehicle slows down after cutting in, or
            ``None`` for no slow-down.
        final_cut_in_speed_mps: Speed it slows down to.
        slow_down_rate_mps2: Rate of the slow-down, a magnitude.
        set_speed_mps: Controller set speed.
        lane_count: Number of lanes, at least 2.
        duration_s: Scenario duration.
        seed: Simulation seed.
        name: Scenario label.
        background: Optional background actors; marked as background.
        background_events: Scheduled events of the background actors.

    Raises:
        pydantic.ValidationError: If the parameters give an invalid scenario.
        ScenarioFeasibilityError: If the scenario is valid but not feasible.
    """
    events: list[dict[str, Any]] = [
        {
            "event_type": "lane_change",
            "actor_id": "cut_in_vehicle",
            "start_time_s": lane_change_start_s,
            "target_lane_index": 0,
            "duration_s": lane_change_duration_s,
        }
    ]
    description = "A slower vehicle from the left lane cuts in ahead of the ego"
    if slow_down_start_s is not None:
        events.append(
            {
                "event_type": "speed_change",
                "actor_id": "cut_in_vehicle",
                "start_time_s": slow_down_start_s,
                "target_speed_mps": final_cut_in_speed_mps,
                "acceleration_mps2": slow_down_rate_mps2,
            }
        )
        description += " and then slows further"
    return _assemble(
        name=name,
        description=description + ".",
        scenario_type=ScenarioType.CUT_IN,
        lane_count=lane_count,
        ego_speed_mps=ego_speed_mps,
        actors=[
            {
                "actor_id": "cut_in_vehicle",
                "vehicle": _vehicle(_ahead_of_ego_m(initial_gap_m), 1, cut_in_speed_mps),
            }
        ],
        events=events,
        duration_s=duration_s,
        seed=seed,
        controller=ControllerConfig(desired_speed_mps=set_speed_mps, parameters=parameters),
        requirements=(NO_COLLISION, MIN_TTC_1_5_S, MIN_HEADWAY_0_6_S),
        background=background,
        background_events=background_events,
    )


@dataclass(frozen=True)
class StopAndGoCycle:
    """One stop of the lead in a stop-and-go scenario.

    Attributes:
        stop_start_s: Time at which the lead starts braking to a standstill.
        resume_start_s: Time at which it pulls away again.
        resume_speed_mps: Speed it accelerates to.
    """

    stop_start_s: float
    resume_start_s: float
    resume_speed_mps: float


DEFAULT_STOP_AND_GO_CYCLES: Final = (
    StopAndGoCycle(stop_start_s=3.0, resume_start_s=10.0, resume_speed_mps=8.0),
    StopAndGoCycle(stop_start_s=18.0, resume_start_s=25.0, resume_speed_mps=10.0),
)


def stop_and_go(
    parameters: ControllerParameters,
    *,
    ego_speed_mps: float = 10.0,
    lead_speed_mps: float = 10.0,
    initial_gap_m: float = 20.0,
    cycles: Sequence[StopAndGoCycle] = DEFAULT_STOP_AND_GO_CYCLES,
    lead_deceleration_mps2: float = 2.5,
    lead_acceleration_mps2: float = 1.5,
    set_speed_mps: float = 15.0,
    lane_count: int = 1,
    duration_s: float = 35.0,
    seed: int = 42,
    min_distance_m: float = 1.0,
    name: str = "stop_and_go_congestion",
    background: Sequence[TrafficActorConfig] = (),
    background_events: Sequence[AnyScenarioEvent] = (),
) -> ScenarioConfig:
    """Build a stop-and-go scenario: the lead stops and pulls away, once per cycle.

    Args:
        parameters: Controller tuning, for example ``v1_clean``.
        ego_speed_mps: Initial ego speed.
        lead_speed_mps: Initial lead speed.
        initial_gap_m: Initial bumper-to-bumper gap from ego to lead.
        cycles: The lead's stops, in time order; at least one.
        lead_deceleration_mps2: Braking rate of the lead, a magnitude.
        lead_acceleration_mps2: Acceleration of the lead when it pulls away.
        set_speed_mps: Controller set speed.
        lane_count: Number of lanes; the ego and the lead are in lane 0.
        duration_s: Scenario duration.
        seed: Simulation seed.
        min_distance_m: Threshold of the minimum-distance requirement SR-003.
        name: Scenario label.
        background: Optional background actors; marked as background.
        background_events: Scheduled events of the background actors.

    Raises:
        ValueError: If there is no cycle or the cycles are out of order.
        pydantic.ValidationError: If the parameters give an invalid scenario.
        ScenarioFeasibilityError: If the scenario is valid but not feasible.
    """
    if not cycles:
        raise ValueError("stop_and_go needs at least one cycle")
    times = [t for cycle in cycles for t in (cycle.stop_start_s, cycle.resume_start_s)]
    if any(later <= earlier for earlier, later in itertools.pairwise(times)):
        raise ValueError("cycle times must increase: stop, resume, stop, resume, ...")
    events: list[dict[str, Any]] = []
    for cycle in cycles:
        events.append(
            {
                "event_type": "speed_change",
                "actor_id": "lead",
                "start_time_s": cycle.stop_start_s,
                "target_speed_mps": 0.0,
                "acceleration_mps2": lead_deceleration_mps2,
            }
        )
        events.append(
            {
                "event_type": "speed_change",
                "actor_id": "lead",
                "start_time_s": cycle.resume_start_s,
                "target_speed_mps": cycle.resume_speed_mps,
                "acceleration_mps2": lead_acceleration_mps2,
            }
        )
    count = len(cycles)
    times_text = "once" if count == 1 else "twice" if count == 2 else f"{count} times"
    return _assemble(
        name=name,
        description=f"The lead vehicle stops and pulls away {times_text} in slow traffic.",
        scenario_type=ScenarioType.STOP_AND_GO,
        lane_count=lane_count,
        ego_speed_mps=ego_speed_mps,
        actors=[
            {
                "actor_id": "lead",
                "vehicle": _vehicle(_ahead_of_ego_m(initial_gap_m), 0, lead_speed_mps),
            }
        ],
        events=events,
        duration_s=duration_s,
        seed=seed,
        controller=ControllerConfig(desired_speed_mps=set_speed_mps, parameters=parameters),
        requirements=(NO_COLLISION, min_distance_requirement(min_distance_m)),
        background=background,
        background_events=background_events,
    )


def background_traffic(
    *,
    lanes: Sequence[int],
    vehicles_per_lane: int,
    first_position_m: float,
    spacing_m: float,
    speed_mps: float,
    speed_spread_mps: float = 0.0,
    seed: int = 0,
    id_prefix: str = "bg",
) -> tuple[TrafficActorConfig, ...]:
    """Return evenly spaced background vehicles at constant speed, marked as background.

    All vehicles in one lane share one speed, so they keep their spacing. With a
    ``speed_spread_mps`` above zero, each lane's speed is drawn uniformly from
    ``speed_mps ± speed_spread_mps`` by a generator seeded with ``seed``; the same seed
    gives the same traffic. No global random state is used.

    Args:
        lanes: Lanes to fill.
        vehicles_per_lane: Number of vehicles per lane.
        first_position_m: Centre position of the rearmost vehicle in each lane.
        spacing_m: Distance between consecutive vehicle centres in a lane.
        speed_mps: Mean speed.
        speed_spread_mps: Largest deviation of a lane's speed from ``speed_mps``.
        seed: Seed of the speed generator, for example the scenario seed.
        id_prefix: Prefix of the actor identifiers, e.g. ``bg_l1_0``.

    Raises:
        ValueError: If a count, spacing or speed is out of range.
    """
    if vehicles_per_lane < 1:
        raise ValueError("vehicles_per_lane must be at least 1")
    if spacing_m <= VEHICLE_LENGTH_M:
        raise ValueError(f"spacing_m must exceed the vehicle length of {VEHICLE_LENGTH_M} m")
    if speed_spread_mps < 0.0 or speed_mps - speed_spread_mps < 0.0:
        raise ValueError("speeds must stay at or above 0 m/s")
    if speed_mps + speed_spread_mps > MAX_SPEED_MPS:
        raise ValueError(f"speeds must stay at or below {MAX_SPEED_MPS} m/s")
    rng = random.Random(seed)
    actors: list[TrafficActorConfig] = []
    for lane in lanes:
        lane_speed_mps = round(rng.uniform(-1.0, 1.0) * speed_spread_mps + speed_mps, 3)
        for index in range(vehicles_per_lane):
            actors.append(
                TrafficActorConfig(
                    actor_id=f"{id_prefix}_l{lane}_{index}",
                    background=True,
                    vehicle=VehicleConfig(
                        initial_position_m=first_position_m + index * spacing_m,
                        initial_lane_index=lane,
                        initial_speed_mps=lane_speed_mps,
                    ),
                )
            )
    return tuple(actors)


def with_background(
    scenario: ScenarioConfig,
    actors: Sequence[TrafficActorConfig],
    events: Sequence[AnyScenarioEvent] = (),
) -> ScenarioConfig:
    """Return ``scenario`` with extra background actors and their scheduled events.

    The original scenario is not modified. The result is validated and checked for
    feasibility; :meth:`ScenarioConfig.without_background` reverses it.

    Raises:
        pydantic.ValidationError: If the result is not a valid scenario.
        ScenarioFeasibilityError: If the result is not feasible.
    """
    data = scenario.model_dump(mode="json")
    data["actors"].extend(
        actor.model_copy(update={"background": True}).model_dump(mode="json") for actor in actors
    )
    data["events"].extend(event.model_dump(mode="json") for event in events)
    return require_feasible(ScenarioConfig.model_validate(data))


__all__ = [
    "CONTROL_PERIOD_S",
    "DEFAULT_STOP_AND_GO_CYCLES",
    "EGO_START_POSITION_M",
    "TIME_STEP_S",
    "VEHICLE_LENGTH_M",
    "StopAndGoCycle",
    "background_traffic",
    "cut_in",
    "emergency_braking",
    "min_distance_requirement",
    "stop_and_go",
    "with_background",
]
