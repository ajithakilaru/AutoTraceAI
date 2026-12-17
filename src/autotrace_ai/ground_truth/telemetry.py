"""The telemetry table of a run: true and observed signals side by side, at a fixed rate.

One row per control step, so the sampling frequency is the control rate
``1 / control_period_s`` (10 Hz in every sample scenario). A collision ends a run at
the physics step where it is detected, so the last interval of a collision run may be
shorter than the control period, by a whole number of physics steps.

The table puts true kinematics next to what the controller observed, so it is ground
truth: comparing the two columns would reveal an observation fault. Blind diagnosis
reads the public :class:`~autotrace_ai.schemas.SimulationResult` instead.

Every field carries two extra attributes, shown in ``docs/data_dictionary.md``:
``tier`` (``public`` if the same value is also in the public telemetry, otherwise
``ground truth``) and ``availability`` (when the value is present).
"""

from typing import Annotated, Any, Final, Literal, Self

from pydantic import Field, StringConstraints, model_validator

from autotrace_ai.schemas.base import (
    MAX_LANE_INDEX,
    MAX_SCENARIO_DURATION_S,
    ActorId,
    RunId,
    Sha256Hex,
    StrictModel,
)
from autotrace_ai.schemas.telemetry import ControllerState

PUBLIC: Final = "public"
GROUND_TRUTH: Final = "ground truth"
ALWAYS: Final = "always"
WITH_TARGET: Final = "when the ego has a target (a vehicle ahead in its path); else null"
WITH_LEAD: Final = "when the controller's sensor reports a lead; else null"
WITH_SIGNALS: Final = (
    "when the run's signal trace is available and an ideal sensor reports a lead; else null"
)
WITH_STATUS: Final = "when the controller reports its status (the ACC/AEB controller does)"

EventLabel = Annotated[
    str, StringConstraints(pattern=r"^[a-z][a-z0-9_]{0,31}:(speed_change|lane_change)$")
]
"""A scripted scenario event, written ``<actor_id>:<event_type>``."""


def _signal(description: str, *, tier: str, availability: str, **constraints: Any) -> Any:
    """Return a field definition with its tier and availability attached."""
    return Field(
        description=description,
        json_schema_extra={"tier": tier, "availability": availability},
        **constraints,
    )


class TelemetryRow(StrictModel):
    """All recorded signals of one control step.

    The ego's *target* is the nearest vehicle ahead whose footprint overlaps the ego's
    path laterally, judged from true positions, headings and vehicle sizes (see
    ``docs/safety_metrics.md``). The controller's *lead* is what its lane-based sensor
    reports. The two are the same vehicle while vehicles keep their lanes; during a
    lane change the target can switch earlier than the lead.
    """

    step_index: int = _signal(
        "Control step number, starting at 0.", tier=PUBLIC, availability=ALWAYS, ge=0
    )
    time_s: float = _signal(
        "Simulation time of the sample.",
        tier=PUBLIC,
        availability=ALWAYS,
        ge=0.0,
        le=MAX_SCENARIO_DURATION_S,
    )
    ego_position_m: float = _signal(
        "True ego centre position along the road.",
        tier=PUBLIC,
        availability=ALWAYS,
        ge=-1_000.0,
        le=100_000.0,
    )
    ego_lateral_position_m: float = _signal(
        "True ego centre offset from the centre of lane 0.",
        tier=GROUND_TRUTH,
        availability=ALWAYS,
        ge=-50.0,
        le=50.0,
    )
    ego_lane_index: int = _signal(
        "Lane the ego centre is in.", tier=PUBLIC, availability=ALWAYS, ge=0, le=MAX_LANE_INDEX
    )
    ego_heading_rad: float = _signal(
        "True ego heading relative to the road.",
        tier=GROUND_TRUTH,
        availability=ALWAYS,
        ge=-3.1416,
        le=3.1416,
    )
    ego_speed_mps: float = _signal(
        "True ego speed along the road.", tier=PUBLIC, availability=ALWAYS, ge=0.0, le=100.0
    )
    ego_acceleration_mps2: float = _signal(
        "Actual ego acceleration: change of the true speed over the preceding interval, "
        "divided by its length. 0 at step 0 by convention.",
        tier=PUBLIC,
        availability=ALWAYS,
        ge=-15.0,
        le=15.0,
    )
    target_id: ActorId | None = _signal(
        "The ego's target: nearest vehicle ahead in its path.",
        tier=GROUND_TRUTH,
        availability=WITH_TARGET,
        default=None,
    )
    target_position_m: float | None = _signal(
        "True target centre position along the road.",
        tier=GROUND_TRUTH,
        availability=WITH_TARGET,
        default=None,
        ge=-1_000.0,
        le=100_000.0,
    )
    target_lateral_position_m: float | None = _signal(
        "True target centre offset from the centre of lane 0.",
        tier=GROUND_TRUTH,
        availability=WITH_TARGET,
        default=None,
        ge=-50.0,
        le=50.0,
    )
    target_speed_mps: float | None = _signal(
        "True target speed along the road.",
        tier=GROUND_TRUTH,
        availability=WITH_TARGET,
        default=None,
        ge=0.0,
        le=100.0,
    )
    target_acceleration_mps2: float | None = _signal(
        "Actual target acceleration, defined like ego_acceleration_mps2.",
        tier=GROUND_TRUTH,
        availability=WITH_TARGET,
        default=None,
        ge=-15.0,
        le=15.0,
    )
    true_distance_m: float | None = _signal(
        "True bumper-to-bumper clearance to the target, between the footprints' bounding "
        "boxes along the road. Negative if they overlap.",
        tier=GROUND_TRUTH,
        availability=WITH_TARGET,
        default=None,
        ge=-50.0,
        le=100_000.0,
    )
    true_relative_velocity_mps: float | None = _signal(
        "True target speed minus true ego speed; negative while closing.",
        tier=GROUND_TRUTH,
        availability=WITH_TARGET,
        default=None,
        ge=-100.0,
        le=100.0,
    )
    ideal_distance_m: float | None = _signal(
        "Gap to the lead as a fault-free sensor reported it, before any fault.",
        tier=GROUND_TRUTH,
        availability=WITH_SIGNALS,
        default=None,
        ge=0.0,
        le=500.0,
    )
    ideal_relative_velocity_mps: float | None = _signal(
        "Relative speed of the lead as a fault-free sensor reported it, before any fault.",
        tier=GROUND_TRUTH,
        availability=WITH_SIGNALS,
        default=None,
        ge=-100.0,
        le=100.0,
    )
    observed_lead_detected: bool = _signal(
        "Whether the controller's sensor reported a lead.", tier=PUBLIC, availability=ALWAYS
    )
    observed_distance_m: float | None = _signal(
        "Gap to the lead as the controller observed it, after any observation fault.",
        tier=PUBLIC,
        availability=WITH_LEAD,
        default=None,
        ge=0.0,
        le=500.0,
    )
    observed_relative_velocity_mps: float | None = _signal(
        "Relative speed of the lead as the controller observed it, after any fault.",
        tier=PUBLIC,
        availability=WITH_LEAD,
        default=None,
        ge=-100.0,
        le=100.0,
    )
    requested_acceleration_mps2: float = _signal(
        "Acceleration the controller requested: its final command after arbitration and "
        "limits. Recorded also at the final step, where it was not applied.",
        tier=PUBLIC,
        availability=ALWAYS,
        ge=-12.0,
        le=6.0,
    )
    applied_acceleration_mps2: float | None = _signal(
        "Command that reached the vehicle, after any actuation fault.",
        tier=GROUND_TRUTH,
        availability="when the run's signal trace is available; else null",
        default=None,
        ge=-12.0,
        le=6.0,
    )
    controller_state: ControllerState | None = _signal(
        "Controller state after this step's transition.",
        tier=PUBLIC,
        availability=WITH_STATUS,
        default=None,
    )
    aeb_active: bool | None = _signal(
        "Whether emergency braking was commanded at this step.",
        tier=PUBLIC,
        availability=WITH_STATUS,
        default=None,
    )
    collision: bool = _signal(
        "Whether the simulator reports the ego in a collision. Only the final sample of a "
        "run can be true.",
        tier=GROUND_TRUTH,
        availability=ALWAYS,
    )
    collision_actor_id: ActorId | None = _signal(
        "Collision partner: the vehicle whose footprint is nearest the ego's.",
        tier=GROUND_TRUTH,
        availability="when collision is true; else null",
        default=None,
    )
    events_started: tuple[EventLabel, ...] = _signal(
        "Scripted scenario events that started since the previous sample, as "
        "'<actor_id>:<event_type>'.",
        tier=PUBLIC,
        availability="always; empty at most steps",
        default=(),
    )

    @model_validator(mode="after")
    def _check_groups(self) -> Self:
        target = (
            self.target_position_m,
            self.target_lateral_position_m,
            self.target_speed_mps,
            self.target_acceleration_mps2,
            self.true_distance_m,
            self.true_relative_velocity_mps,
        )
        if self.target_id is None and any(value is not None for value in target):
            raise ValueError("target values must be null when there is no target")
        if self.target_id is not None and any(value is None for value in target):
            raise ValueError("a target needs every target value")
        if (self.ideal_distance_m is None) != (self.ideal_relative_velocity_mps is None):
            raise ValueError("ideal distance and relative velocity are given together")
        observed = (self.observed_distance_m, self.observed_relative_velocity_mps)
        if self.observed_lead_detected != all(value is not None for value in observed):
            raise ValueError("observed lead values are present exactly when a lead is detected")
        if self.observed_lead_detected is False and any(v is not None for v in observed):
            raise ValueError("observed lead values must be null when no lead is detected")
        if (self.controller_state is None) != (self.aeb_active is None):
            raise ValueError("controller_state and aeb_active are given together")
        if self.collision_actor_id is not None and not self.collision:
            raise ValueError("collision_actor_id requires a collision")
        return self


class TelemetryTable(StrictModel):
    """The telemetry of one run, sampled at the control rate."""

    schema_version: Literal[1] = Field(default=1, description="Schema version.")
    run_id: RunId = Field(description="Run the table belongs to.")
    scenario_hash: Sha256Hex = Field(description="Hash of the scenario that was run.")
    sampling_period_s: float = Field(
        gt=0.0,
        le=1.0,
        description="Interval between rows: the scenario's control period. Only the last "
        "interval of a collision run may be shorter.",
    )
    physics_time_step_s: float = Field(
        gt=0.0, le=0.1, description="Physics integration step of the run."
    )
    rows: tuple[TelemetryRow, ...] = Field(
        min_length=1, description="One row per control step, in time order."
    )

    @model_validator(mode="after")
    def _check_series(self) -> Self:
        for expected_index, row in enumerate(self.rows):
            if row.step_index != expected_index:
                raise ValueError("rows must have consecutive step_index values starting at 0")
        for previous, current in zip(self.rows, self.rows[1:], strict=False):
            if current.time_s <= previous.time_s:
                raise ValueError("row time_s must increase strictly")
        return self
