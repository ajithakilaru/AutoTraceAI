"""Deterministic open-loop test controller for verifying the simulation integration.

The controller under test is :class:`autotrace_ai.control.controller.AccAebController`.
This module holds a trivial open-loop controller used to check kinematics against
closed-form values and to provoke collisions. It is simulation-only.

It sees only the observation it is given: this module must not import ground
truth (``tests/integration/test_boundary.py`` checks this).
"""

from autotrace_ai.schemas.scenario import ControllerConfig
from autotrace_ai.schemas.telemetry import ControllerAction, ControllerStatus, VehicleObservation


class ConstantAccelerationController:
    """Open loop: commands the same acceleration and zero steering at every step.

    With 0 it holds the initial speed; it ignores the lead vehicle entirely.

    Args:
        acceleration_mps2: The command; negative to brake.
    """

    def __init__(self, acceleration_mps2: float = 0.0) -> None:
        self._action = ControllerAction(acceleration_mps2=acceleration_mps2)

    def reset(self, config: ControllerConfig, control_period_s: float) -> None:
        """Nothing to prepare; the command does not depend on the configuration."""

    def act(self, observation: VehicleObservation) -> ControllerAction:
        """Return the constant command."""
        return self._action

    def status(self) -> ControllerStatus | None:
        """Return ``None``: this controller has no internal state."""
        return None
