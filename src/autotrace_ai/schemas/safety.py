"""Safety requirements, the settings of the safety oracle, and run verdicts.

Every threshold in this module and in ``configs/safety`` is a project-specific research
assumption, chosen for failure-analysis experiments in simulation. None is taken from,
or claims to satisfy, an automotive safety standard. ``docs/safety_metrics.md`` gives
the definition of each metric and the reason for each value.
"""

from enum import StrEnum
from typing import Annotated, Final, Literal, Self

from pydantic import Field, StringConstraints, field_validator, model_validator

from autotrace_ai.schemas.base import MAX_SCENARIO_DURATION_S, StrictModel

RequirementId = Annotated[str, StringConstraints(pattern=r"^SR-[0-9]{3}$")]


class Unit(StrEnum):
    """SI units that a safety threshold or metric value can be expressed in."""

    METRE = "m"
    SECOND = "s"
    METRE_PER_SECOND_SQUARED = "m/s^2"
    METRE_PER_SECOND_CUBED = "m/s^3"


class SafetyMetric(StrEnum):
    """Quantities a safety requirement can constrain.

    ``min_*`` metrics must stay at or above the threshold, ``max_*`` metrics at or
    below it, and ``no_collision`` takes no threshold.
    """

    NO_COLLISION = "no_collision"
    MIN_DISTANCE = "min_distance"
    MIN_TIME_TO_COLLISION = "min_time_to_collision"
    MIN_TIME_HEADWAY = "min_time_headway"
    MAX_BRAKE_RESPONSE_TIME = "max_brake_response_time"
    MAX_DECELERATION = "max_deceleration"
    MAX_JERK = "max_jerk"
    MAX_TIME_BELOW_CRITICAL_TTC = "max_time_below_critical_ttc"

    @property
    def is_upper_limit(self) -> bool:
        """Whether the requirement holds when the metric stays at or below the threshold."""
        return self.value.startswith("max_")


# Metric -> (required unit, largest threshold accepted in that unit).
_THRESHOLD_RULES: Final[dict[SafetyMetric, tuple[Unit, float]]] = {
    SafetyMetric.MIN_DISTANCE: (Unit.METRE, 100.0),
    SafetyMetric.MIN_TIME_TO_COLLISION: (Unit.SECOND, 10.0),
    SafetyMetric.MIN_TIME_HEADWAY: (Unit.SECOND, 5.0),
    SafetyMetric.MAX_BRAKE_RESPONSE_TIME: (Unit.SECOND, 10.0),
    SafetyMetric.MAX_DECELERATION: (Unit.METRE_PER_SECOND_SQUARED, 15.0),
    SafetyMetric.MAX_JERK: (Unit.METRE_PER_SECOND_CUBED, 500.0),
    SafetyMetric.MAX_TIME_BELOW_CRITICAL_TTC: (Unit.SECOND, MAX_SCENARIO_DURATION_S),
}


def metric_unit(metric: SafetyMetric) -> Unit | None:
    """Return the unit of ``metric``, or ``None`` for ``no_collision``."""
    rule = _THRESHOLD_RULES.get(metric)
    return None if rule is None else rule[0]


class SafetyRequirement(StrictModel):
    """One requirement a run must satisfy.

    A ``min_*`` requirement holds when the metric stays at or above ``threshold`` for
    the whole run, a ``max_*`` requirement when it stays at or below it.
    ``no_collision`` has no threshold.
    """

    requirement_id: RequirementId = Field(description="Identifier, for example SR-001.")
    description: str = Field(min_length=1, max_length=200, description="What must hold.")
    metric: SafetyMetric = Field(description="Quantity that is constrained.")
    threshold: float | None = Field(
        default=None,
        gt=0.0,
        description="Limit for the metric, in `unit`: a lower limit for min_* metrics, an "
        "upper limit for max_* metrics. Omitted for no_collision.",
    )
    unit: Unit | None = Field(
        default=None, description="SI unit of `threshold`. Must match the metric."
    )

    @model_validator(mode="after")
    def _check_threshold_and_unit(self) -> Self:
        if self.metric is SafetyMetric.NO_COLLISION:
            if self.threshold is not None or self.unit is not None:
                raise ValueError("no_collision takes neither threshold nor unit")
            return self
        expected_unit, max_threshold = _THRESHOLD_RULES[self.metric]
        if self.threshold is None or self.unit is None:
            raise ValueError(f"{self.metric.value} requires both threshold and unit")
        if self.unit is not expected_unit:
            raise ValueError(
                f"{self.metric.value} must use unit '{expected_unit.value}', "
                f"got '{self.unit.value}'"
            )
        if self.threshold > max_threshold:
            raise ValueError(
                f"{self.metric.value} threshold must be at most "
                f"{max_threshold} {expected_unit.value}"
            )
        return self


class RequirementSet(StrictModel):
    """A named set of safety requirements, to judge runs against instead of the scenario's own."""

    schema_version: Literal[1] = Field(default=1, description="Schema version of this file.")
    name: str = Field(pattern=r"^[a-z][a-z0-9_]{0,63}$", description="Short label.")
    description: str = Field(default="", max_length=500, description="Free text.")
    requirements: tuple[SafetyRequirement, ...] = Field(
        min_length=1, max_length=20, description="The requirements. Stored sorted by identifier."
    )

    @field_validator("requirements")
    @classmethod
    def _sort_and_check(cls, value: tuple[SafetyRequirement, ...]) -> tuple[SafetyRequirement, ...]:
        ids = [requirement.requirement_id for requirement in value]
        if len(set(ids)) != len(ids):
            raise ValueError("requirement_id values must be unique")
        return tuple(sorted(value, key=lambda requirement: requirement.requirement_id))


class Verdict(StrEnum):
    """Outcome of judging one run against its safety requirements.

    ``pass``: every requirement was evaluated on valid data and holds. ``fail``: at
    least one requirement is violated on valid data. ``invalid``: the run or its data
    could not be judged, for example because values are missing or the trace is
    inconsistent, and no requirement was found violated. Missing data never gives
    ``pass``.
    """

    PASS = "pass"
    FAIL = "fail"
    INVALID = "invalid"


class SafetyEvaluationConfig(StrictModel):
    """Settings of the deterministic safety oracle: research assumptions, not standards.

    The defaults are the project's evaluation settings ``eval_v1``, also stored in
    ``configs/safety/eval_v1.json``. Each value and its reason is listed in
    ``docs/safety_metrics.md``.
    """

    schema_version: Literal[1] = Field(default=1, description="Schema version of this file.")
    name: str = Field(
        default="eval_v1",
        pattern=r"^[a-z][a-z0-9_]{0,31}$",
        description="Name of these settings, recorded with every evaluation.",
    )
    lateral_overlap_margin_m: float = Field(
        default=0.0,
        ge=0.0,
        le=2.0,
        description="Extra lateral distance at which another vehicle counts as in the ego's "
        "path. 0 means the vehicles' footprints must overlap laterally.",
    )
    ttc_min_closing_speed_mps: float = Field(
        default=0.1,
        gt=0.0,
        le=5.0,
        description="Time-to-collision is defined only while the ego closes on its target "
        "faster than this.",
    )
    critical_ttc_s: float = Field(
        default=1.5,
        gt=0.0,
        le=10.0,
        description="Time-to-collision below which time is counted as critical exposure.",
    )
    headway_min_speed_mps: float = Field(
        default=1.0,
        gt=0.0,
        le=10.0,
        description="Time headway is defined only while the ego is at least this fast.",
    )
    brake_stimulus_deceleration_mps2: float = Field(
        default=2.0,
        gt=0.0,
        le=12.0,
        description="A target braking at least this hard, as a magnitude, is a braking "
        "stimulus for the brake response time.",
    )
    brake_response_deceleration_mps2: float = Field(
        default=0.5,
        gt=0.0,
        le=12.0,
        description="The ego has responded to a stimulus once its true deceleration, as a "
        "magnitude, reaches this.",
    )
