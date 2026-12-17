"""Scenario configuration: road, vehicles, scripted events, simulation and controller.

A scenario is public. It describes the test that was run, and both the execution
side and the diagnosis side may read it. It contains no fault information.

Frame and sign conventions:

* Positions are measured along the road from its start to the vehicle centre.
* Lane 0 is the rightmost lane; indices increase to the left.
* Decelerations are given as positive magnitudes.
"""

from enum import StrEnum
from typing import Annotated, Final, Literal, Self

from pydantic import Field, field_validator, model_validator

from autotrace_ai.hashing import model_hash
from autotrace_ai.schemas.base import (
    EGO_ACTOR_ID,
    MAX_LANE_INDEX,
    MAX_SCENARIO_DURATION_S,
    MAX_SPEED_MPS,
    ActorId,
    StrictModel,
)
from autotrace_ai.schemas.safety import SafetyRequirement

EMERGENCY_DECELERATION_MPS2: Final = 4.0
"""Smallest lead-vehicle deceleration that counts as emergency braking."""

_MULTIPLE_TOLERANCE: Final = 1e-6


def _is_multiple(value: float, step: float) -> bool:
    """Return whether ``value`` is a positive whole multiple of ``step``."""
    ratio = value / step
    return round(ratio) >= 1 and abs(ratio - round(ratio)) < _MULTIPLE_TOLERANCE


class ScenarioType(StrEnum):
    """Supported driving scenarios."""

    EMERGENCY_BRAKING = "emergency_braking"
    CUT_IN = "cut_in"
    STOP_AND_GO = "stop_and_go"


class VehicleConfig(StrictModel):
    """Geometry, performance limits and initial state of one vehicle."""

    length_m: float = Field(default=5.0, ge=2.0, le=20.0, description="Overall length.")
    width_m: float = Field(default=2.0, ge=1.0, le=3.0, description="Overall width.")
    max_speed_mps: float = Field(
        default=50.0, gt=0.0, le=MAX_SPEED_MPS, description="Highest reachable speed."
    )
    max_acceleration_mps2: float = Field(
        default=3.0, gt=0.0, le=6.0, description="Highest forward acceleration."
    )
    max_deceleration_mps2: float = Field(
        default=9.0, gt=0.0, le=12.0, description="Highest braking deceleration, as a magnitude."
    )
    initial_position_m: float = Field(
        ge=0.0, le=10_000.0, description="Initial position of the vehicle centre along the road."
    )
    initial_lane_index: int = Field(
        ge=0, le=MAX_LANE_INDEX, description="Initial lane; 0 is the rightmost lane."
    )
    initial_speed_mps: float = Field(
        ge=0.0, le=MAX_SPEED_MPS, description="Initial speed along the road."
    )

    @model_validator(mode="after")
    def _check_initial_speed(self) -> Self:
        if self.initial_speed_mps > self.max_speed_mps:
            raise ValueError("initial_speed_mps must not exceed max_speed_mps")
        return self


class TrafficActorConfig(StrictModel):
    """A scripted traffic vehicle.

    An actor keeps its speed and lane until a scenario event changes them. A background
    actor is optional traffic: the scenario type does not depend on it, so removing it
    and its events leaves a valid scenario of the same type.
    """

    actor_id: ActorId = Field(description="Unique identifier. 'ego' is reserved.")
    vehicle: VehicleConfig = Field(description="The actor's vehicle.")
    background: bool = Field(
        default=False,
        description="Optional background traffic. The scenario-type rule ignores it, and "
        "scenario minimization may remove it together with its events.",
    )

    @field_validator("actor_id")
    @classmethod
    def _not_ego(cls, value: str) -> str:
        if value == EGO_ACTOR_ID:
            raise ValueError(f"actor_id '{EGO_ACTOR_ID}' is reserved for the vehicle under test")
        return value


class ScenarioEvent(StrictModel):
    """Fields shared by all scripted events. Use one of the concrete event models."""

    actor_id: ActorId = Field(description="Traffic actor the event applies to.")
    start_time_s: float = Field(
        ge=0.0, le=MAX_SCENARIO_DURATION_S, description="Simulation time at which the event starts."
    )


class SpeedChangeEvent(ScenarioEvent):
    """The actor changes speed at a constant rate until it reaches the target speed."""

    event_type: Literal["speed_change"] = Field(
        default="speed_change", description="Selects this event model."
    )
    target_speed_mps: float = Field(ge=0.0, le=MAX_SPEED_MPS, description="Speed to reach.")
    acceleration_mps2: float = Field(
        gt=0.0,
        le=12.0,
        description="Rate of the speed change, as a magnitude. The direction follows "
        "from the target speed.",
    )


class LaneChangeEvent(ScenarioEvent):
    """The actor moves to an adjacent lane over a fixed duration."""

    event_type: Literal["lane_change"] = Field(
        default="lane_change", description="Selects this event model."
    )
    target_lane_index: int = Field(ge=0, le=MAX_LANE_INDEX, description="Lane to move to.")
    duration_s: float = Field(ge=1.0, le=10.0, description="Time the lane change takes.")


AnyScenarioEvent = Annotated[SpeedChangeEvent | LaneChangeEvent, Field(discriminator="event_type")]


class SimulationConfig(StrictModel):
    """Timing and seed of a simulation run."""

    duration_s: float = Field(
        gt=0.0, le=MAX_SCENARIO_DURATION_S, description="Simulated time of the scenario."
    )
    time_step_s: float = Field(ge=0.001, le=0.1, description="Physics integration step.")
    control_period_s: float = Field(
        ge=0.001,
        le=1.0,
        description="Interval between controller updates. A whole multiple of time_step_s.",
    )
    seed: int = Field(ge=0, le=2**32 - 1, description="Seed for all random generators of the run.")

    @model_validator(mode="after")
    def _check_timing(self) -> Self:
        if not _is_multiple(self.control_period_s, self.time_step_s):
            raise ValueError("control_period_s must be a whole multiple of time_step_s")
        if not _is_multiple(self.duration_s, self.control_period_s):
            raise ValueError("duration_s must be a whole multiple of control_period_s")
        return self


class ControllerParameters(StrictModel):
    """A named tuning of the simulation-only ACC/AEB controller, such as ``v1_clean``.

    The thresholds are simulation-only choices for failure analysis research. They are
    not derived from, and make no claim to satisfy, any production automotive standard.
    See ``docs/controllers.md`` for the equations and the reason for each value.
    """

    name: str = Field(
        pattern=r"^[a-z][a-z0-9_]{0,31}$",
        description="Name of this tuning, for example 'v1_clean'. Part of the scenario hash.",
    )
    # Adaptive cruise control
    time_headway_s: float = Field(ge=0.5, le=5.0, description="Desired time gap to the lead.")
    standstill_distance_m: float = Field(
        ge=1.0, le=10.0, description="Desired bumper-to-bumper gap at standstill."
    )
    speed_gain_per_s: float = Field(gt=0.0, le=5.0, description="Gain on the cruise speed error.")
    gap_gain_per_s2: float = Field(gt=0.0, le=5.0, description="Gain on the gap error.")
    relative_speed_gain_per_s: float = Field(
        ge=0.0, le=5.0, description="Gain on the relative speed to the lead."
    )
    max_acceleration_mps2: float = Field(
        gt=0.0, le=6.0, description="Largest acceleration the ACC may command."
    )
    max_deceleration_mps2: float = Field(
        gt=0.0, le=12.0, description="Largest deceleration the ACC may command, a magnitude."
    )
    max_jerk_mps3: float = Field(
        gt=0.0,
        le=50.0,
        description="Largest change of the command per second, in both directions. "
        "Not applied while emergency braking is active.",
    )
    # Standstill
    standstill_speed_mps: float = Field(
        gt=0.0, le=1.0, description="Speed at or below which the ego counts as stopped."
    )
    standstill_hold_deceleration_mps2: float = Field(
        gt=0.0, le=5.0, description="Brake command that holds the stopped ego, a magnitude."
    )
    drive_off_acceleration_mps2: float = Field(
        gt=0.0,
        le=2.0,
        description="Smallest ACC request that ends a standstill and drives off.",
    )
    # Autonomous emergency braking
    aeb_enabled: bool = Field(default=True, description="Whether the AEB supervisor runs.")
    aeb_ttc_threshold_s: float = Field(
        gt=0.0,
        le=10.0,
        description="AEB triggers when the perceived time-to-collision is at or below this.",
    )
    aeb_trigger_deceleration_mps2: float = Field(
        gt=0.0,
        le=12.0,
        description="AEB triggers when the deceleration needed to stop the closing before "
        "the distance margin is used up reaches this, a magnitude.",
    )
    aeb_deceleration_mps2: float = Field(
        gt=0.0, le=12.0, description="Brake command while AEB is active, a magnitude."
    )
    aeb_min_closing_speed_mps: float = Field(
        gt=0.0,
        le=10.0,
        description="AEB considers a lead only if it closes faster than this.",
    )
    aeb_distance_margin_m: float = Field(
        ge=0.0, le=10.0, description="Gap the AEB tries to keep when computing needed deceleration."
    )

    @model_validator(mode="after")
    def _check_consistency(self) -> Self:
        if self.aeb_deceleration_mps2 < self.max_deceleration_mps2:
            raise ValueError("aeb_deceleration_mps2 must be at least the ACC max_deceleration_mps2")
        if self.standstill_hold_deceleration_mps2 > self.max_deceleration_mps2:
            raise ValueError(
                "standstill_hold_deceleration_mps2 must not exceed max_deceleration_mps2"
            )
        return self


class ControllerConfig(StrictModel):
    """The controller under test in a scenario: its set speed and its tuning.

    The controller is a simulation-only test subject for failure analysis. It is not
    production driving software.
    """

    controller_type: Literal["acc_aeb"] = Field(
        default="acc_aeb", description="Controller family: adaptive cruise with AEB."
    )
    desired_speed_mps: float = Field(
        gt=0.0,
        le=MAX_SPEED_MPS,
        description="Set speed: cruise speed when no lead vehicle constrains the ego.",
    )
    parameters: ControllerParameters = Field(description="Tuning of the controller.")


class ScenarioConfig(StrictModel):
    """A complete, validated driving scenario."""

    schema_version: Literal[1] = Field(default=1, description="Schema version of this file.")
    name: str = Field(
        pattern=r"^[a-z][a-z0-9_]{0,63}$", description="Short label. Not part of the hash."
    )
    description: str = Field(
        default="", max_length=500, description="Free text. Not part of the hash."
    )
    scenario_type: ScenarioType = Field(description="Kind of scenario; selects extra checks.")
    lane_count: int = Field(ge=1, le=MAX_LANE_INDEX + 1, description="Number of lanes.")
    lane_width_m: float = Field(default=3.5, ge=2.5, le=4.5, description="Width of each lane.")
    ego: VehicleConfig = Field(description="The vehicle under test.")
    actors: tuple[TrafficActorConfig, ...] = Field(
        min_length=1, max_length=20, description="Traffic actors. Stored sorted by actor_id."
    )
    events: tuple[AnyScenarioEvent, ...] = Field(
        min_length=1, max_length=100, description="Scripted events. Stored sorted by start time."
    )
    simulation: SimulationConfig = Field(description="Timing and seed.")
    controller: ControllerConfig = Field(description="Controller under test.")
    safety_requirements: tuple[SafetyRequirement, ...] = Field(
        min_length=1, max_length=20, description="Requirements the run is judged against."
    )

    # Collections are stored in one canonical order, so the order in which they are
    # written in a file does not change the scenario hash.

    @field_validator("actors")
    @classmethod
    def _sort_actors(cls, value: tuple[TrafficActorConfig, ...]) -> tuple[TrafficActorConfig, ...]:
        return tuple(sorted(value, key=lambda actor: actor.actor_id))

    @field_validator("events")
    @classmethod
    def _sort_events(cls, value: tuple[AnyScenarioEvent, ...]) -> tuple[AnyScenarioEvent, ...]:
        return tuple(sorted(value, key=lambda e: (e.start_time_s, e.actor_id, e.event_type)))

    @field_validator("safety_requirements")
    @classmethod
    def _sort_requirements(
        cls, value: tuple[SafetyRequirement, ...]
    ) -> tuple[SafetyRequirement, ...]:
        return tuple(sorted(value, key=lambda requirement: requirement.requirement_id))

    @model_validator(mode="after")
    def _check_consistency(self) -> Self:
        self._check_unique_identifiers()
        self._check_road_fit()
        self._check_initial_spacing()
        self._check_controller_limits()
        self._check_events()
        return self

    def _check_unique_identifiers(self) -> None:
        actor_ids = [actor.actor_id for actor in self.actors]
        if len(set(actor_ids)) != len(actor_ids):
            raise ValueError("actor_id values must be unique")
        requirement_ids = [r.requirement_id for r in self.safety_requirements]
        if len(set(requirement_ids)) != len(requirement_ids):
            raise ValueError("requirement_id values must be unique")

    def _vehicles(self) -> dict[str, VehicleConfig]:
        return {EGO_ACTOR_ID: self.ego} | {a.actor_id: a.vehicle for a in self.actors}

    def _check_road_fit(self) -> None:
        for vehicle_id, vehicle in self._vehicles().items():
            if vehicle.initial_lane_index >= self.lane_count:
                raise ValueError(
                    f"'{vehicle_id}' starts in lane {vehicle.initial_lane_index}, "
                    f"but the road has {self.lane_count} lane(s)"
                )
            if vehicle.width_m >= self.lane_width_m:
                raise ValueError(f"'{vehicle_id}' is wider than the lane")

    def _check_initial_spacing(self) -> None:
        vehicles = list(self._vehicles().items())
        for index, (first_id, first) in enumerate(vehicles):
            for second_id, second in vehicles[index + 1 :]:
                if first.initial_lane_index != second.initial_lane_index:
                    continue
                centre_distance_m = abs(first.initial_position_m - second.initial_position_m)
                if centre_distance_m <= (first.length_m + second.length_m) / 2:
                    raise ValueError(f"'{first_id}' and '{second_id}' overlap at the start")

    def _check_controller_limits(self) -> None:
        parameters = self.controller.parameters
        if self.controller.desired_speed_mps > self.ego.max_speed_mps:
            raise ValueError("controller desired_speed_mps exceeds the ego max_speed_mps")
        if parameters.max_acceleration_mps2 > self.ego.max_acceleration_mps2:
            raise ValueError("controller max_acceleration_mps2 exceeds the ego limit")
        # The ACC limit is at most the AEB command (checked in ControllerParameters).
        if parameters.aeb_deceleration_mps2 > self.ego.max_deceleration_mps2:
            raise ValueError("controller aeb_deceleration_mps2 exceeds the ego limit")

    def _check_events(self) -> None:
        """Check actor references, timing and feasibility, then the scenario-type rule."""
        duration_s = self.simulation.duration_s
        vehicles = {actor.actor_id: actor.vehicle for actor in self.actors}
        speed_mps = {actor_id: v.initial_speed_mps for actor_id, v in vehicles.items()}
        lane = {actor_id: v.initial_lane_index for actor_id, v in vehicles.items()}
        lane_free_from_s = dict.fromkeys(vehicles, 0.0)
        seen: set[tuple[str, str, float]] = set()
        # What each actor does over the scenario, for the scenario-type rule.
        hard_brakers: set[str] = set()
        brakers: set[str] = set()
        accelerators: set[str] = set()
        enters_ego_lane: set[str] = set()

        for event in self.events:
            actor_id = event.actor_id
            if actor_id not in vehicles:
                raise ValueError(f"event references unknown actor '{actor_id}'")
            if event.start_time_s >= duration_s:
                raise ValueError(
                    f"event for '{actor_id}' starts at {event.start_time_s} s, "
                    f"not before the scenario ends at {duration_s} s"
                )
            key = (actor_id, event.event_type, event.start_time_s)
            if key in seen:
                raise ValueError(
                    f"'{actor_id}' has two {event.event_type} events at {event.start_time_s} s"
                )
            seen.add(key)
            vehicle = vehicles[actor_id]

            if isinstance(event, SpeedChangeEvent):
                if event.target_speed_mps > vehicle.max_speed_mps:
                    raise ValueError(f"target speed exceeds max_speed_mps of '{actor_id}'")
                if event.target_speed_mps == speed_mps[actor_id]:
                    raise ValueError(f"speed change for '{actor_id}' does not change its speed")
                braking = event.target_speed_mps < speed_mps[actor_id]
                limit_mps2 = (
                    vehicle.max_deceleration_mps2 if braking else vehicle.max_acceleration_mps2
                )
                if event.acceleration_mps2 > limit_mps2:
                    raise ValueError(
                        f"speed change for '{actor_id}' needs {event.acceleration_mps2} m/s², "
                        f"above the vehicle limit of {limit_mps2} m/s²"
                    )
                if braking:
                    brakers.add(actor_id)
                    if event.acceleration_mps2 >= EMERGENCY_DECELERATION_MPS2:
                        hard_brakers.add(actor_id)
                else:
                    accelerators.add(actor_id)
                speed_mps[actor_id] = event.target_speed_mps
            else:
                if event.target_lane_index >= self.lane_count:
                    raise ValueError(f"lane change for '{actor_id}' targets a lane off the road")
                if abs(event.target_lane_index - lane[actor_id]) != 1:
                    raise ValueError(f"lane change for '{actor_id}' must go to an adjacent lane")
                if event.start_time_s < lane_free_from_s[actor_id]:
                    raise ValueError(f"lane changes for '{actor_id}' overlap in time")
                end_time_s = event.start_time_s + event.duration_s
                if end_time_s > duration_s:
                    raise ValueError(f"lane change for '{actor_id}' ends after the scenario")
                if event.target_lane_index == self.ego.initial_lane_index:
                    enters_ego_lane.add(actor_id)
                lane[actor_id] = event.target_lane_index
                lane_free_from_s[actor_id] = end_time_s

        # The scenario-type rule must hold without background actors, so that removing
        # them never invalidates the scenario.
        principal = {actor.actor_id for actor in self.actors if not actor.background}
        enters_ego_lane &= principal
        leads = {
            actor_id
            for actor_id, vehicle in vehicles.items()
            if actor_id in principal
            and vehicle.initial_lane_index == self.ego.initial_lane_index
            and vehicle.initial_position_m > self.ego.initial_position_m
        }
        if self.scenario_type is ScenarioType.EMERGENCY_BRAKING and not leads & hard_brakers:
            raise ValueError(
                "emergency_braking needs a vehicle ahead in the ego lane that brakes at "
                f"{EMERGENCY_DECELERATION_MPS2} m/s² or more"
            )
        if self.scenario_type is ScenarioType.CUT_IN and not enters_ego_lane:
            raise ValueError("cut_in needs an actor that changes into the ego lane")
        if self.scenario_type is ScenarioType.STOP_AND_GO and not leads & brakers & accelerators:
            raise ValueError(
                "stop_and_go needs a vehicle ahead in the ego lane that both slows down "
                "and speeds up"
            )

    def without_background(self) -> "ScenarioConfig":
        """Return a copy without the background actors and their events.

        The result is validated again. It is always valid, because the scenario-type
        rule is checked on the other actors only.
        """
        background = {actor.actor_id for actor in self.actors if actor.background}
        data = self.model_dump(mode="json")
        data["actors"] = [a for a in data["actors"] if a["actor_id"] not in background]
        data["events"] = [e for e in data["events"] if e["actor_id"] not in background]
        return ScenarioConfig.model_validate(data)

    def scenario_hash(self) -> str:
        """Return the deterministic SHA-256 identifier of this scenario.

        The hash covers every field that can change the behaviour of a run, including
        the seed. ``name`` and ``description`` are labels and are left out. The order
        in which actors, events and requirements were written does not matter.
        """
        return model_hash(self, exclude={"name", "description"})
