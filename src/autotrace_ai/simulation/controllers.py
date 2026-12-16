"""Deterministic test controllers for verifying the simulation integration.

These controllers are simulation-only. They exist to exercise the simulator and to
produce analysable behaviour, including failures. They are not production driving
software and have had no safety engineering applied.

They see only the observation they are given: this module must not import ground
truth (``tests/test_boundary.py`` checks this).
"""

from autotrace_ai.schemas.scenario import ControllerConfig
from autotrace_ai.schemas.telemetry import ControllerAction, VehicleObservation


class ConstantAccelerationController:
    """Open loop: commands the same acceleration and zero steering at every step.

    With 0 it holds the initial speed; it ignores the lead vehicle entirely. Useful for
    checking kinematics against closed-form values and for provoking collisions.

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


class SimpleAdaptiveCruiseController:
    """A linear, stateless adaptive cruise controller driven by ``ControllerConfig``.

    The command is the smaller of a cruise term and, when a lead is detected, a
    following term, clipped to the configured limits::

        a_cruise  = speed_gain * (desired_speed - ego_speed)
        a_follow  = gap_gain * (gap - (standstill_distance + time_headway * ego_speed))
                    + relative_speed_gain * relative_speed
        a         = clip(min(a_cruise, a_follow), -max_deceleration, max_acceleration)

    There is no anticipation, no jerk limit and no collision-avoidance logic.
    """

    def __init__(self) -> None:
        self._config: ControllerConfig | None = None

    def reset(self, config: ControllerConfig, control_period_s: float) -> None:
        """Take the gains and limits for a new run. The control period is not needed."""
        self._config = config

    def act(self, observation: VehicleObservation) -> ControllerAction:
        """Return the acceleration command for ``observation``."""
        if self._config is None:
            raise RuntimeError("call reset(config, control_period_s) before act()")
        config = self._config
        speed_mps = observation.ego_speed_mps
        acceleration_mps2 = config.speed_gain_per_s * (config.desired_speed_mps - speed_mps)
        if (
            observation.lead_distance_m is not None
            and observation.lead_relative_speed_mps is not None
        ):
            desired_gap_m = config.standstill_distance_m + config.time_headway_s * speed_mps
            follow_mps2 = (
                config.gap_gain_per_s2 * (observation.lead_distance_m - desired_gap_m)
                + config.relative_speed_gain_per_s * observation.lead_relative_speed_mps
            )
            acceleration_mps2 = min(acceleration_mps2, follow_mps2)
        acceleration_mps2 = min(
            max(acceleration_mps2, -config.max_deceleration_mps2), config.max_acceleration_mps2
        )
        return ControllerAction(acceleration_mps2=acceleration_mps2)
