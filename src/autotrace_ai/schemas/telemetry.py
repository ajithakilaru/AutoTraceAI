"""Public run data: what the vehicle under test measured, commanded and did.

Everything here is observable, in the sense that an on-board logger could record it.
It is the only run data a blind diagnosis may read. True distances to other vehicles
and anything about injected faults are kept in :mod:`autotrace_ai.ground_truth`.
"""

from enum import StrEnum
from typing import Literal, Self

from pydantic import AwareDatetime, Field, model_validator

from autotrace_ai.schemas.base import (
    MAX_LANE_INDEX,
    MAX_SCENARIO_DURATION_S,
    RunId,
    Sha256Hex,
    StrictModel,
)
from autotrace_ai.schemas.scenario import ScenarioType


class EgoState(StrictModel):
    """Motion of the vehicle under test, as measured by its own odometry."""

    position_m: float = Field(
        ge=0.0, le=100_000.0, description="Position of the vehicle centre along the road."
    )
    lane_index: int = Field(ge=0, le=MAX_LANE_INDEX, description="Current lane; 0 is rightmost.")
    speed_mps: float = Field(ge=0.0, le=100.0, description="Speed along the road.")
    acceleration_mps2: float = Field(
        ge=-15.0, le=15.0, description="Measured acceleration; negative while braking."
    )


class VehicleObservation(StrictModel):
    """What the controller is given: ego speed and the vehicle ahead in its lane.

    This is the perceived value. If an observation fault is active, it differs from
    the true value, and the true value is not recorded here.
    """

    ego_speed_mps: float = Field(ge=0.0, le=100.0, description="Measured ego speed.")
    lead_detected: bool = Field(description="Whether a vehicle ahead is detected.")
    lead_distance_m: float | None = Field(
        default=None,
        ge=0.0,
        le=500.0,
        description="Perceived bumper-to-bumper gap to the lead. Null if none is detected.",
    )
    lead_relative_speed_mps: float | None = Field(
        default=None,
        ge=-100.0,
        le=100.0,
        description="Perceived lead speed minus ego speed; negative while closing. "
        "Null if no lead is detected.",
    )

    @model_validator(mode="after")
    def _check_lead_fields(self) -> Self:
        has_values = self.lead_distance_m is not None and self.lead_relative_speed_mps is not None
        has_none = self.lead_distance_m is None and self.lead_relative_speed_mps is None
        if self.lead_detected and not has_values:
            raise ValueError("a detected lead needs lead_distance_m and lead_relative_speed_mps")
        if not self.lead_detected and not has_none:
            raise ValueError("lead values must be null when no lead is detected")
        return self


class ControllerAction(StrictModel):
    """The command issued by the controller, before any actuation fault."""

    acceleration_mps2: float = Field(
        ge=-12.0, le=6.0, description="Commanded acceleration; negative to brake."
    )
    steering_angle_rad: float = Field(
        default=0.0, ge=-0.7, le=0.7, description="Commanded front-wheel angle; positive is left."
    )


class ControllerState(StrEnum):
    """Operating state of the ACC/AEB controller."""

    FREE_DRIVING = "free_driving"
    FOLLOWING = "following"
    EMERGENCY_BRAKING = "emergency_braking"
    STOPPED = "stopped"


class ControllerStatus(StrictModel):
    """Internal state the controller reports with each command, as an on-board log would.

    The final command itself is ``TelemetrySample.action``. Every value here is
    computed from the observation, never from true simulator state.
    """

    state: ControllerState = Field(description="State after this step's transition.")
    acc_request_mps2: float = Field(
        ge=-12.0,
        le=6.0,
        description="Adaptive cruise request, within the ACC's own acceleration limits.",
    )
    requested_acceleration_mps2: float = Field(
        ge=-12.0,
        le=6.0,
        description="Request after arbitration (AEB, standstill hold or ACC), before the "
        "jerk limit.",
    )
    aeb_active: bool = Field(description="Whether emergency braking is commanded at this step.")
    perceived_ttc_s: float | None = Field(
        default=None,
        ge=0.0,
        description="Time-to-collision computed from the observation. Null when no lead "
        "is detected or the lead is not closing faster than the AEB minimum closing speed.",
    )
    estimated_lead_acceleration_mps2: float | None = Field(
        default=None,
        description="Lead acceleration estimated from consecutive observations; negative "
        "while braking. Null when no lead is detected. Unbounded, because a perception "
        "error can produce any value.",
    )


class TelemetrySample(StrictModel):
    """Everything recorded on the public channel at one control step."""

    step_index: int = Field(ge=0, description="Control step number, starting at 0.")
    time_s: float = Field(
        ge=0.0, le=MAX_SCENARIO_DURATION_S, description="Simulation time of the sample."
    )
    ego: EgoState = Field(description="Measured ego motion.")
    observation: VehicleObservation = Field(description="Observation given to the controller.")
    action: ControllerAction = Field(
        description="Final command returned by the controller, after arbitration and limits."
    )
    controller_status: ControllerStatus | None = Field(
        default=None,
        description="Controller state and intermediate requests. Null for controllers that "
        "report none.",
    )


class ExperimentMetadata(StrictModel):
    """Public description of a run, sufficient to reproduce it.

    It deliberately contains nothing about injected faults. In particular it does not
    carry the experiment hash, because that hash differs between a nominal and a
    faulty run of the same scenario and would reveal that a fault is present.
    """

    schema_version: Literal[1] = Field(default=1, description="Schema version.")
    run_id: RunId = Field(description="Opaque run identifier. Must not encode the fault.")
    scenario_name: str = Field(min_length=1, max_length=64, description="Scenario label.")
    scenario_type: ScenarioType = Field(description="Kind of scenario.")
    scenario_hash: Sha256Hex = Field(description="Hash of the scenario configuration.")
    seed: int = Field(ge=0, le=2**32 - 1, description="Seed used by the run.")
    backend_name: str = Field(min_length=1, max_length=64, description="Simulation backend.")
    backend_version: str = Field(min_length=1, max_length=64, description="Backend version.")
    autotrace_version: str = Field(min_length=1, max_length=64, description="Package version.")
    dependency_versions: dict[str, str] = Field(
        default_factory=dict, description="Installed version of each relevant dependency."
    )
    created_at_utc: AwareDatetime = Field(description="Wall-clock time the run started.")


class TerminationReason(StrEnum):
    """Why a run ended."""

    COMPLETED = "completed"
    COLLISION = "collision"


class SimulationResult(StrictModel):
    """The public record of one run: metadata plus the telemetry time series."""

    schema_version: Literal[1] = Field(default=1, description="Schema version.")
    metadata: ExperimentMetadata = Field(description="Public run metadata.")
    samples: tuple[TelemetrySample, ...] = Field(
        min_length=1, description="Telemetry, one sample per control step, in time order."
    )
    termination_reason: TerminationReason = Field(description="Why the run ended.")
    collision_time_s: float | None = Field(
        default=None,
        ge=0.0,
        le=MAX_SCENARIO_DURATION_S,
        description="Time of the collision. Null unless the run ended in one.",
    )

    @model_validator(mode="after")
    def _check_series(self) -> Self:
        for expected_index, sample in enumerate(self.samples):
            if sample.step_index != expected_index:
                raise ValueError("samples must have consecutive step_index values starting at 0")
        for previous, current in zip(self.samples, self.samples[1:], strict=False):
            if current.time_s <= previous.time_s:
                raise ValueError("sample time_s must increase strictly")
        collided = self.termination_reason is TerminationReason.COLLISION
        if collided != (self.collision_time_s is not None):
            raise ValueError("collision_time_s must be set exactly when the run ends in collision")
        return self
