"""Safety requirements attached to a scenario."""

from enum import StrEnum
from typing import Annotated, Final, Self

from pydantic import Field, StringConstraints, model_validator

from autotrace_ai.schemas.base import StrictModel

RequirementId = Annotated[str, StringConstraints(pattern=r"^SR-[0-9]{3}$")]


class Unit(StrEnum):
    """SI units that a safety threshold can be expressed in."""

    METRE = "m"
    SECOND = "s"


class SafetyMetric(StrEnum):
    """Quantities a safety requirement can constrain."""

    NO_COLLISION = "no_collision"
    MIN_DISTANCE = "min_distance"
    MIN_TIME_TO_COLLISION = "min_time_to_collision"
    MIN_TIME_HEADWAY = "min_time_headway"


# Metric -> (required unit, largest threshold accepted in that unit).
_THRESHOLD_RULES: Final[dict[SafetyMetric, tuple[Unit, float]]] = {
    SafetyMetric.MIN_DISTANCE: (Unit.METRE, 100.0),
    SafetyMetric.MIN_TIME_TO_COLLISION: (Unit.SECOND, 10.0),
    SafetyMetric.MIN_TIME_HEADWAY: (Unit.SECOND, 5.0),
}


class SafetyRequirement(StrictModel):
    """One requirement a run must satisfy.

    For the ``min_*`` metrics the requirement holds when the metric stays at or above
    ``threshold`` for the whole run. ``no_collision`` has no threshold.
    """

    requirement_id: RequirementId = Field(description="Identifier, for example SR-001.")
    description: str = Field(min_length=1, max_length=200, description="What must hold.")
    metric: SafetyMetric = Field(description="Quantity that is constrained.")
    threshold: float | None = Field(
        default=None,
        gt=0.0,
        description="Lower limit for the metric, in `unit`. Omitted for no_collision.",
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
