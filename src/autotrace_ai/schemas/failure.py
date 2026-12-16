"""The public description of how a run failed."""

from enum import StrEnum
from typing import Literal, Self

from pydantic import Field, model_validator

from autotrace_ai.schemas.base import MAX_SCENARIO_DURATION_S, RunId, Sha256Hex, StrictModel
from autotrace_ai.schemas.safety import RequirementId
from autotrace_ai.schemas.scenario import ScenarioType


class FailureMode(StrEnum):
    """The most severe way in which a run violated its requirements."""

    COLLISION = "collision"
    DISTANCE_VIOLATION = "distance_violation"
    TIME_TO_COLLISION_VIOLATION = "time_to_collision_violation"
    TIME_HEADWAY_VIOLATION = "time_headway_violation"


class FailureSignature(StrictModel):
    """Compact description of a failed run, safe to give to a blind diagnosis.

    It states which requirements were violated and when, plus context taken from the
    ego's own measurements. It holds no true distance, no true relative speed and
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
    ego_speed_at_violation_mps: float = Field(
        ge=0.0, le=100.0, description="Measured ego speed at the earliest violation."
    )
    peak_deceleration_mps2: float = Field(
        ge=0.0,
        le=15.0,
        description="Largest measured ego deceleration in the run, as a magnitude.",
    )

    @model_validator(mode="after")
    def _check_requirement_ids(self) -> Self:
        ids = list(self.violated_requirement_ids)
        if ids != sorted(set(ids)):
            raise ValueError("violated_requirement_ids must be sorted and unique")
        return self
