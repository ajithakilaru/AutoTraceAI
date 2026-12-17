"""Results of the deterministic safety oracle for one run.

Metric values are computed from true kinematics, so they reveal true distances and
speeds: this is ground truth, for the execution layer, the benchmark evaluator and
reports. The public summary of a failed run is
:class:`~autotrace_ai.schemas.FailureSignature`.
"""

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
from autotrace_ai.schemas.safety import RequirementId, SafetyMetric, Unit, Verdict


class MetricStatus(StrEnum):
    """Whether a metric could be computed, and how its value is to be read.

    ``valid``: the value is exact for the recorded samples. ``lower_bound``: the true
    value is at least the reported one, because the run ended first (a brake response
    still pending). ``not_applicable``: the data is complete but the situation the
    metric measures never arose, for example no closing target for time-to-collision.
    ``invalid``: the data needed is missing or inconsistent.
    """

    VALID = "valid"
    LOWER_BOUND = "lower_bound"
    NOT_APPLICABLE = "not_applicable"
    INVALID = "invalid"


class MetricValue(StrictModel):
    """One safety metric of one run."""

    status: MetricStatus = Field(description="Whether and how the value can be used.")
    value: float | None = Field(
        default=None,
        description="The metric, in `unit`. Present exactly for valid and lower_bound.",
    )
    unit: Unit = Field(description="SI unit of `value`.")
    time_s: float | None = Field(
        default=None,
        ge=0.0,
        le=MAX_SCENARIO_DURATION_S,
        description="When the value occurred: the sample of a minimum or maximum, or the "
        "stimulus of the worst brake response. Null for accumulated metrics.",
    )
    actor_id: ActorId | None = Field(
        default=None, description="Other vehicle involved at that time, if any."
    )
    note: str = Field(default="", max_length=300, description="Why a value is missing, if so.")

    @model_validator(mode="after")
    def _check_value(self) -> Self:
        has_value = self.status in (MetricStatus.VALID, MetricStatus.LOWER_BOUND)
        if has_value != (self.value is not None):
            raise ValueError("value must be present exactly for valid and lower_bound metrics")
        return self


METRIC_FIELD: Final[dict[SafetyMetric, str]] = {
    SafetyMetric.MIN_DISTANCE: "min_distance",
    SafetyMetric.MIN_TIME_TO_COLLISION: "min_time_to_collision",
    SafetyMetric.MIN_TIME_HEADWAY: "min_time_headway",
    SafetyMetric.MAX_BRAKE_RESPONSE_TIME: "max_brake_response_time",
    SafetyMetric.MAX_DECELERATION: "max_deceleration",
    SafetyMetric.MAX_JERK: "max_jerk",
    SafetyMetric.MAX_TIME_BELOW_CRITICAL_TTC: "time_below_critical_ttc",
}
"""Field of :class:`SafetyMetrics` that holds the value each requirement metric limits."""


class SafetyMetrics(StrictModel):
    """Every deterministic safety metric of one run. Definitions: ``docs/safety_metrics.md``."""

    collision: bool = Field(description="Whether the ego collided.")
    collision_time_s: float | None = Field(
        default=None,
        ge=0.0,
        le=MAX_SCENARIO_DURATION_S,
        description="Time of the collision. Null without one.",
    )
    collision_actor_id: ActorId | None = Field(
        default=None, description="Collision partner. Null without a collision."
    )
    min_distance: MetricValue = Field(
        description="Minimum bumper-to-bumper clearance to the target, in m."
    )
    min_time_to_collision: MetricValue = Field(
        description="Minimum valid time-to-collision to the target, in s."
    )
    min_time_headway: MetricValue = Field(description="Minimum time headway to the target, in s.")
    max_brake_response_time: MetricValue = Field(
        description="Longest time from a braking stimulus to the ego's braking response, in s."
    )
    max_deceleration: MetricValue = Field(
        description="Largest actual ego deceleration, as a magnitude, in m/s^2."
    )
    max_jerk: MetricValue = Field(
        description="Largest magnitude of the ego's actual longitudinal jerk, in m/s^3."
    )
    time_below_critical_ttc: MetricValue = Field(
        description="Total time with a valid time-to-collision below the critical value, in s."
    )

    @model_validator(mode="after")
    def _check_collision(self) -> Self:
        if self.collision != (self.collision_time_s is not None):
            raise ValueError("collision_time_s must be set exactly when there is a collision")
        if self.collision_actor_id is not None and not self.collision:
            raise ValueError("collision_actor_id requires a collision")
        return self

    def value_of(self, metric: SafetyMetric) -> MetricValue:
        """Return the metric that a requirement on ``metric`` limits.

        Raises:
            KeyError: For ``no_collision``, which is judged from ``collision``.
        """
        value: MetricValue = getattr(self, METRIC_FIELD[metric])
        return value


class RequirementStatus(StrEnum):
    """Outcome of one requirement.

    ``undetermined`` means the metric was invalid, or only a lower bound that does not
    settle the question; it never counts as satisfied.
    """

    SATISFIED = "satisfied"
    VIOLATED = "violated"
    UNDETERMINED = "undetermined"


class SafetyMetricResult(StrictModel):
    """Outcome of one safety requirement for one run, computed from true kinematics."""

    requirement_id: RequirementId = Field(description="Requirement that was evaluated.")
    metric: SafetyMetric = Field(description="Metric of the requirement.")
    status: RequirementStatus = Field(description="Satisfied, violated or undetermined.")
    threshold: float | None = Field(
        default=None, description="Limit of the requirement, in `unit`. Null for no_collision."
    )
    value: float | None = Field(
        default=None,
        description="Worst value of the metric over the run, in `unit`. Null if the "
        "metric has no value, for example no_collision or not applicable.",
    )
    unit: Unit | None = Field(default=None, description="SI unit of `value` and `threshold`.")
    first_violation_time_s: float | None = Field(
        default=None,
        ge=0.0,
        le=MAX_SCENARIO_DURATION_S,
        description="Time of the first violation. Null unless violated.",
    )
    actor_id: ActorId | None = Field(
        default=None, description="Other vehicle involved at the first violation, if any."
    )
    note: str = Field(default="", max_length=300, description="Explanation, if needed.")

    @model_validator(mode="after")
    def _check_consistency(self) -> Self:
        violated = self.status is RequirementStatus.VIOLATED
        if violated != (self.first_violation_time_s is not None):
            raise ValueError("first_violation_time_s must be set exactly when violated")
        if self.value is not None and self.unit is None:
            raise ValueError("a value needs its unit")
        if self.threshold is not None and self.unit is None:
            raise ValueError("a threshold needs its unit")
        return self


class SafetyEvaluation(StrictModel):
    """The safety oracle's judgement of one run."""

    schema_version: Literal[1] = Field(default=1, description="Schema version.")
    run_id: RunId = Field(description="Run that was judged.")
    scenario_hash: Sha256Hex = Field(description="Hash of the scenario that was run.")
    config_name: str = Field(min_length=1, max_length=32, description="Oracle settings used.")
    config_hash: Sha256Hex = Field(description="Hash of the oracle settings used.")
    verdict: Verdict = Field(description="pass, fail or invalid.")
    invalid_reasons: tuple[str, ...] = Field(
        default=(),
        description="Why the run or its data could not be judged. Empty unless "
        "some requirement is undetermined or the data is invalid.",
    )
    metrics: SafetyMetrics | None = Field(
        default=None, description="All metrics. Null if the data could not be read at all."
    )
    requirement_results: tuple[SafetyMetricResult, ...] = Field(
        default=(), description="One result per requirement, sorted by identifier."
    )
    first_violation_time_s: float | None = Field(
        default=None,
        ge=0.0,
        le=MAX_SCENARIO_DURATION_S,
        description="Earliest violation of any requirement. Null unless the verdict is fail.",
    )

    @model_validator(mode="after")
    def _check_verdict(self) -> Self:
        statuses = [result.status for result in self.requirement_results]
        violated = [
            result.first_violation_time_s
            for result in self.requirement_results
            if result.first_violation_time_s is not None
        ]
        if (self.verdict is Verdict.FAIL) != bool(violated):
            raise ValueError("the verdict is fail exactly when a requirement is violated")
        if self.verdict is Verdict.PASS and (
            self.invalid_reasons
            or self.metrics is None
            or not statuses
            or any(status is not RequirementStatus.SATISFIED for status in statuses)
        ):
            raise ValueError("pass requires valid data and every requirement satisfied")
        if self.verdict is Verdict.INVALID and not self.invalid_reasons:
            raise ValueError("an invalid verdict needs at least one reason")
        if self.first_violation_time_s != (min(violated) if violated else None):
            raise ValueError("first_violation_time_s must be the earliest violation")
        return self
