"""True simulator state and the safety results computed from it.

This is reference data for the safety oracle. It carries no fault label, but it does
carry true distances and speeds, and comparing those with the observed values would
reveal an observation fault. Blind diagnosis therefore must not read it.
"""

from typing import Literal, Self

from pydantic import Field, model_validator

from autotrace_ai.schemas.base import (
    EGO_ACTOR_ID,
    MAX_LANE_INDEX,
    MAX_SCENARIO_DURATION_S,
    ActorId,
    RunId,
    StrictModel,
)
from autotrace_ai.schemas.safety import RequirementId, SafetyMetric, Unit
from autotrace_ai.schemas.telemetry import ControllerAction, VehicleObservation


class ActorState(StrictModel):
    """True motion of one vehicle at one instant."""

    actor_id: ActorId = Field(description="'ego' or a traffic actor identifier.")
    position_m: float = Field(
        ge=-1_000.0, le=100_000.0, description="Position of the vehicle centre along the road."
    )
    lateral_position_m: float = Field(
        ge=-50.0, le=50.0, description="Offset from the centre of lane 0; positive is left."
    )
    lane_index: int = Field(ge=0, le=MAX_LANE_INDEX, description="Lane the centre is in.")
    speed_mps: float = Field(ge=0.0, le=100.0, description="Speed along the road.")
    acceleration_mps2: float = Field(
        ge=-15.0, le=15.0, description="Acceleration actually applied; negative while braking."
    )
    heading_rad: float = Field(
        default=0.0, ge=-3.1416, le=3.1416, description="Heading relative to the road direction."
    )


class WorldState(StrictModel):
    """True state of every vehicle at one control step, as reported by the backend."""

    step_index: int = Field(ge=0, description="Control step number, starting at 0.")
    time_s: float = Field(ge=0.0, le=MAX_SCENARIO_DURATION_S, description="Simulation time.")
    ego: ActorState = Field(description="True state of the vehicle under test.")
    actors: tuple[ActorState, ...] = Field(description="True state of every traffic actor.")
    collision: bool = Field(default=False, description="Whether the ego is in a collision.")

    @model_validator(mode="after")
    def _check_identifiers(self) -> Self:
        if self.ego.actor_id != EGO_ACTOR_ID:
            raise ValueError(f"ego state must have actor_id '{EGO_ACTOR_ID}'")
        ids = [actor.actor_id for actor in self.actors]
        if EGO_ACTOR_ID in ids or len(set(ids)) != len(ids):
            raise ValueError("actor states must have unique identifiers other than 'ego'")
        return self


class GroundTruthTrace(StrictModel):
    """True kinematics of a whole run, aligned step by step with the telemetry."""

    schema_version: Literal[1] = Field(default=1, description="Schema version.")
    run_id: RunId = Field(description="Run the trace belongs to.")
    samples: tuple[WorldState, ...] = Field(
        min_length=1, description="One world state per control step, in time order."
    )

    @model_validator(mode="after")
    def _check_series(self) -> Self:
        for expected_index, sample in enumerate(self.samples):
            if sample.step_index != expected_index:
                raise ValueError("samples must have consecutive step_index values starting at 0")
        for previous, current in zip(self.samples, self.samples[1:], strict=False):
            if current.time_s <= previous.time_s:
                raise ValueError("sample time_s must increase strictly")
        return self


class SignalSample(StrictModel):
    """The controller's signals at one control step, before and after the fault layer.

    Pairs what a fault-free sensor reported with what the controller was given, and
    what the controller commanded with what reached the vehicle. In a nominal run each
    pair is equal. The difference shows a fault directly, so this is ground truth.
    """

    step_index: int = Field(ge=0, description="Control step number, starting at 0.")
    time_s: float = Field(ge=0.0, le=MAX_SCENARIO_DURATION_S, description="Simulation time.")
    true_observation: VehicleObservation = Field(
        description="Observation of a fault-free sensor, from the true state."
    )
    perceived_observation: VehicleObservation = Field(
        description="Observation given to the controller, after any observation fault."
    )
    commanded_action: ControllerAction = Field(description="Command issued by the controller.")
    applied_action: ControllerAction = Field(
        description="Command sent to the simulator, after any actuation fault. Recorded "
        "also for the final step, where it was computed but not applied."
    )


class SignalTrace(StrictModel):
    """True and perceived controller signals of a whole run, aligned with the telemetry."""

    schema_version: Literal[1] = Field(default=1, description="Schema version.")
    run_id: RunId = Field(description="Run the trace belongs to.")
    samples: tuple[SignalSample, ...] = Field(
        min_length=1, description="One sample per control step, in time order."
    )

    @model_validator(mode="after")
    def _check_series(self) -> Self:
        for expected_index, sample in enumerate(self.samples):
            if sample.step_index != expected_index:
                raise ValueError("samples must have consecutive step_index values starting at 0")
        for previous, current in zip(self.samples, self.samples[1:], strict=False):
            if current.time_s <= previous.time_s:
                raise ValueError("sample time_s must increase strictly")
        return self


class SafetyMetricResult(StrictModel):
    """Outcome of one safety requirement for one run, computed from true kinematics."""

    requirement_id: RequirementId = Field(description="Requirement that was evaluated.")
    metric: SafetyMetric = Field(description="Metric of the requirement.")
    satisfied: bool = Field(description="Whether the requirement held for the whole run.")
    value: float | None = Field(
        default=None,
        description="Worst value of the metric over the run, in `unit`. Null if the "
        "metric has no value, for example no_collision.",
    )
    unit: Unit | None = Field(default=None, description="SI unit of `value`.")
    first_violation_time_s: float | None = Field(
        default=None,
        ge=0.0,
        le=MAX_SCENARIO_DURATION_S,
        description="Time of the first violation. Null if satisfied.",
    )

    @model_validator(mode="after")
    def _check_consistency(self) -> Self:
        if self.satisfied != (self.first_violation_time_s is None):
            raise ValueError("first_violation_time_s must be set exactly when not satisfied")
        if (self.value is None) != (self.unit is None):
            raise ValueError("value and unit must be given together")
        return self
