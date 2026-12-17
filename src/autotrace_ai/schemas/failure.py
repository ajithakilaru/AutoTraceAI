"""The public description of how a run failed."""

from enum import StrEnum
from typing import Final, Literal, Self

from pydantic import Field, model_validator

from autotrace_ai.schemas.base import (
    MAX_SCENARIO_DURATION_S,
    ActorId,
    RunId,
    Sha256Hex,
    StrictModel,
)
from autotrace_ai.schemas.safety import RequirementId, SafetyMetric
from autotrace_ai.schemas.scenario import ScenarioType


class FailureMode(StrEnum):
    """Kind of requirement violation, listed from most to least severe."""

    COLLISION = "collision"
    DISTANCE_VIOLATION = "distance_violation"
    TIME_TO_COLLISION_VIOLATION = "time_to_collision_violation"
    TIME_HEADWAY_VIOLATION = "time_headway_violation"
    BRAKE_RESPONSE_VIOLATION = "brake_response_violation"
    CRITICAL_TTC_EXPOSURE_VIOLATION = "critical_ttc_exposure_violation"
    DECELERATION_VIOLATION = "deceleration_violation"
    JERK_VIOLATION = "jerk_violation"

    @property
    def severity_rank(self) -> int:
        """Position in the severity order; 0 is the most severe."""
        return list(FailureMode).index(self)


FAILURE_MODE_BY_METRIC: Final[dict[SafetyMetric, FailureMode]] = {
    SafetyMetric.NO_COLLISION: FailureMode.COLLISION,
    SafetyMetric.MIN_DISTANCE: FailureMode.DISTANCE_VIOLATION,
    SafetyMetric.MIN_TIME_TO_COLLISION: FailureMode.TIME_TO_COLLISION_VIOLATION,
    SafetyMetric.MIN_TIME_HEADWAY: FailureMode.TIME_HEADWAY_VIOLATION,
    SafetyMetric.MAX_BRAKE_RESPONSE_TIME: FailureMode.BRAKE_RESPONSE_VIOLATION,
    SafetyMetric.MAX_TIME_BELOW_CRITICAL_TTC: FailureMode.CRITICAL_TTC_EXPOSURE_VIOLATION,
    SafetyMetric.MAX_DECELERATION: FailureMode.DECELERATION_VIOLATION,
    SafetyMetric.MAX_JERK: FailureMode.JERK_VIOLATION,
}
"""The failure mode that a violation of each metric's requirement represents."""


class SignatureEventKind(StrEnum):
    """Kinds of event in a failure signature's event pattern."""

    SCENARIO_EVENT = "scenario_event"
    CONTROLLER_STATE = "controller_state"
    AEB_ACTIVATED = "aeb_activated"
    AEB_RELEASED = "aeb_released"
    REQUIREMENT_VIOLATION = "requirement_violation"
    COLLISION = "collision"


class SignatureEvent(StrictModel):
    """One event in the sequence that led to a failure.

    ``detail`` holds, by kind: the event type of a scenario event (``speed_change`` or
    ``lane_change``); the new controller state; the violated metric of a requirement
    violation; and is empty for AEB and collision events.
    """

    time_s: float = Field(
        ge=0.0, le=MAX_SCENARIO_DURATION_S, description="Simulation time of the event."
    )
    kind: SignatureEventKind = Field(description="Kind of event.")
    actor_id: ActorId | None = Field(
        default=None,
        description="Other vehicle involved: the scripted actor of a scenario event, the "
        "collision partner, or the ego's target at a violation. Null if none.",
    )
    detail: str = Field(default="", max_length=64, description="Kind-specific detail, see above.")
    requirement_id: RequirementId | None = Field(
        default=None, description="Violated requirement. Set exactly for requirement violations."
    )

    @model_validator(mode="after")
    def _check_requirement(self) -> Self:
        is_violation = self.kind is SignatureEventKind.REQUIREMENT_VIOLATION
        if is_violation != (self.requirement_id is not None):
            raise ValueError("requirement_id must be set exactly for requirement violations")
        return self


class FailureSignature(StrictModel):
    """Compact description of a failed run, safe to give to a blind diagnosis.

    It states which requirements were violated and when, the other vehicle involved,
    and the sequence of observable events around the failure, plus context taken from
    the ego's own measurements. It holds no true distance, no true relative speed and
    nothing about faults, so comparing it with the telemetry cannot reveal a fault.
    """

    schema_version: Literal[1] = Field(default=1, description="Schema version.")
    run_id: RunId = Field(description="Run the signature belongs to.")
    scenario_hash: Sha256Hex = Field(description="Hash of the scenario that was run.")
    scenario_type: ScenarioType = Field(description="Kind of scenario.")
    failure_mode: FailureMode = Field(description="Most severe violation in the run.")
    violated_requirement_ids: tuple[RequirementId, ...] = Field(
        min_length=1, description="Violated requirements, sorted and unique."
    )
    first_violation_time_s: float = Field(
        ge=0.0, le=MAX_SCENARIO_DURATION_S, description="Time of the earliest violation."
    )
    affected_actor_id: ActorId | None = Field(
        default=None,
        description="Vehicle involved in the most severe violation: the collision partner, "
        "or the ego's target when it occurred. Null if the violation involves no other "
        "vehicle, for example a jerk limit.",
    )
    ego_speed_at_violation_mps: float = Field(
        ge=0.0, le=100.0, description="Measured ego speed at the earliest violation."
    )
    peak_deceleration_mps2: float = Field(
        ge=0.0,
        le=15.0,
        description="Largest measured ego deceleration in the run, as a magnitude.",
    )
    event_pattern: tuple[SignatureEvent, ...] = Field(
        default=(),
        max_length=500,
        description="Scenario events, controller state changes, AEB activations and "
        "releases, requirement violations and the collision, in time order.",
    )

    @model_validator(mode="after")
    def _check_consistency(self) -> Self:
        ids = list(self.violated_requirement_ids)
        if ids != sorted(set(ids)):
            raise ValueError("violated_requirement_ids must be sorted and unique")
        times = [event.time_s for event in self.event_pattern]
        if times != sorted(times):
            raise ValueError("event_pattern must be in time order")
        violation_ids = {
            event.requirement_id for event in self.event_pattern if event.requirement_id is not None
        }
        if self.event_pattern and violation_ids != set(ids):
            raise ValueError(
                "the requirement violations in event_pattern must be exactly the violated "
                "requirements"
            )
        return self
