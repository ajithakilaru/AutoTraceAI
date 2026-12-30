"""Interventions: component repairs, and changes of the environment as a contrast.

An intervention is public. It names components of the vehicle under test, never a
fault. The execution layer applies it without telling the requester whether a fault
was configured on the component, so a blind counterfactual investigation can ask
"what happens if the distance sensing is ideal?" without access to the hidden fault
configuration. If the component was not faulty, the intervention changes nothing.
"""

from enum import StrEnum
from typing import Self

from pydantic import Field, field_validator, model_validator

from autotrace_ai.schemas.base import StrictModel


class Component(StrEnum):
    """Signal paths of the vehicle under test that an intervention can restore."""

    BRAKE_ACTUATION = "brake_actuation"
    """From the controller's braking command to the brake taking effect."""
    DISTANCE_SENSING = "distance_sensing"
    """Measurement of the gap to the lead vehicle."""
    RELATIVE_SPEED_SENSING = "relative_speed_sensing"
    """Measurement of the lead's speed relative to the ego."""


class Intervention(StrictModel):
    """Components that behave nominally in a run, whatever the hidden configuration says.

    The empty intervention, the default, changes nothing.
    """

    restore_nominal: tuple[Component, ...] = Field(
        default=(),
        max_length=len(Component),
        description="Components forced to nominal behaviour for the whole run. Stored "
        "sorted; each at most once.",
    )

    @field_validator("restore_nominal")
    @classmethod
    def _sort_unique(cls, value: tuple[Component, ...]) -> tuple[Component, ...]:
        if len(set(value)) != len(value):
            raise ValueError("each component may be restored at most once")
        return tuple(sorted(value))

    def restores(self, component: Component) -> bool:
        """Return whether ``component`` is forced to nominal behaviour."""
        return component in self.restore_nominal


class EnvironmentChangeKind(StrEnum):
    """Ways to make a scenario easier without touching the vehicle under test."""

    LARGER_INITIAL_GAP = "larger_initial_gap"
    """Every traffic actor starts farther ahead by ``gap_increase_m``."""
    GENTLER_BRAKING = "gentler_braking"
    """Every braking event of a traffic actor uses ``braking_scale`` times its rate."""


class EnvironmentChange(StrictModel):
    """A change of the scenario that reduces its difficulty.

    This is not a repair. If a failure disappears after such a change, that shows only
    that an easier scenario is easier; it says nothing about any component.
    """

    kind: EnvironmentChangeKind = Field(description="What is changed.")
    gap_increase_m: float | None = Field(
        default=None, gt=0.0, le=200.0, description="For larger_initial_gap only."
    )
    braking_scale: float | None = Field(
        default=None, gt=0.0, lt=1.0, description="For gentler_braking only; a factor below 1."
    )

    @model_validator(mode="after")
    def _check_parameter(self) -> Self:
        gap = self.kind is EnvironmentChangeKind.LARGER_INITIAL_GAP
        if gap != (self.gap_increase_m is not None) or gap == (self.braking_scale is not None):
            raise ValueError(f"{self.kind.value} needs exactly its own parameter")
        return self


class ExperimentPurpose(StrEnum):
    """Why an investigation runs a simulation."""

    REPRODUCTION = "reproduction"
    """Nothing changed: the failure must repeat before anything is concluded."""
    COMPONENT_REPAIR = "component_repair"
    """Components restored to nominal in the unchanged scenario."""
    ENVIRONMENT_CHANGE = "environment_change"
    """An easier scenario with unchanged components. Context, never support."""
