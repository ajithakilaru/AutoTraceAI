"""Component interventions: requests to run a scenario with named components made nominal.

An intervention is public. It names components of the vehicle under test, never a
fault. The execution layer applies it without telling the requester whether a fault
was configured on the component, so a blind counterfactual investigation can ask
"what happens if the distance sensing is ideal?" without access to the hidden fault
configuration. If the component was not faulty, the intervention changes nothing.
"""

from enum import StrEnum

from pydantic import Field, field_validator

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
