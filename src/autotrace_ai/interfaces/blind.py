"""Interfaces that see public data only."""

from typing import Protocol, runtime_checkable

from autotrace_ai.schemas.scenario import ControllerConfig
from autotrace_ai.schemas.telemetry import ControllerAction, VehicleObservation


@runtime_checkable
class DrivingController(Protocol):
    """A simulation-only controller for the vehicle under test.

    A controller receives the processed, possibly faulty observation and nothing else.
    It has no access to true simulator state.
    """

    def reset(self, config: ControllerConfig, control_period_s: float) -> None:
        """Prepare for a new run.

        Args:
            config: Controller parameters, in SI units.
            control_period_s: Time between two calls of :meth:`act`.
        """
        ...

    def act(self, observation: VehicleObservation) -> ControllerAction:
        """Return the command for the current control step.

        Must be deterministic: the same sequence of inputs after :meth:`reset` gives
        the same sequence of commands.
        """
        ...
