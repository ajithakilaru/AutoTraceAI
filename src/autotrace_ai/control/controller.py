"""The ACC/AEB controller: explicit states, transitions and command arbitration.

States and transitions, evaluated once per control step in this order:

1. **EMERGENCY_BRAKING**. Entered from any moving state when the AEB supervisor
   triggers. Left for STOPPED when the ego speed falls to standstill_speed_mps, or,
   when the AEB releases (lead lost or no longer closing), for the state rule 2 or 3
   selects.
2. **STOPPED**. Entered when the ego speed is at or below standstill_speed_mps and the
   ACC does not ask to accelerate. Left when the ACC request reaches
   drive_off_acceleration_mps2 and the path is clear: no lead is detected, or the lead
   moves away (relative speed above 0). The ego therefore does not creep up to a
   stopped vehicle.
3. **FOLLOWING** when a detected lead constrains the ACC request, otherwise
   **FREE_DRIVING**.

Arbitration: EMERGENCY_BRAKING commands ``-aeb_deceleration_mps2`` and overrides the
ACC; STOPPED commands ``-standstill_hold_deceleration_mps2``; FOLLOWING and
FREE_DRIVING command the ACC request. The jerk limit then applies, except during
EMERGENCY_BRAKING (see :mod:`autotrace_ai.control.limits`).

Reset: :meth:`AccAebController.reset` returns to FREE_DRIVING with a previous command
of 0 m/s², so a run starts without memory of an earlier run.
"""

import math

from autotrace_ai.control.acc import AccRequest, acc_request
from autotrace_ai.control.aeb import aeb_releases, aeb_triggers, assess_collision_risk
from autotrace_ai.control.lead import LeadAccelerationEstimator, LeadInput, lead_input
from autotrace_ai.control.limits import clip_command, limit_jerk
from autotrace_ai.schemas.scenario import ControllerConfig, ControllerParameters
from autotrace_ai.schemas.telemetry import (
    ControllerAction,
    ControllerState,
    ControllerStatus,
    VehicleObservation,
)


class AccAebController:
    """Adaptive cruise control with an AEB supervisor that can override it.

    Simulation-only research controller; not production driving software. It
    implements :class:`~autotrace_ai.interfaces.blind.DrivingController` and reads
    nothing but the observation passed to :meth:`act`.
    """

    def __init__(self) -> None:
        self._config: ControllerConfig | None = None
        self._control_period_s = 0.0
        self._state = ControllerState.FREE_DRIVING
        self._previous_command_mps2 = 0.0
        self._status: ControllerStatus | None = None
        self._lead_estimator = LeadAccelerationEstimator(1.0)

    @property
    def state(self) -> ControllerState:
        """Current state."""
        return self._state

    def reset(self, config: ControllerConfig, control_period_s: float) -> None:
        """Take the set speed and tuning, and clear all state from a previous run.

        Raises:
            ValueError: If ``control_period_s`` is not a positive, finite number.
        """
        if not (math.isfinite(control_period_s) and control_period_s > 0.0):
            raise ValueError("control_period_s must be positive and finite")
        self._config = config
        self._control_period_s = control_period_s
        self._state = ControllerState.FREE_DRIVING
        self._previous_command_mps2 = 0.0
        self._status = None
        self._lead_estimator = LeadAccelerationEstimator(control_period_s)

    def act(self, observation: VehicleObservation) -> ControllerAction:
        """Return the arbitrated, limited command for ``observation``.

        Raises:
            RuntimeError: If :meth:`reset` has not been called.
        """
        if self._config is None:
            raise RuntimeError("call reset(config, control_period_s) before act()")
        parameters = self._config.parameters
        speed_mps = observation.ego_speed_mps
        acc = acc_request(observation, self._config.desired_speed_mps, parameters)
        lead = lead_input(observation)
        lead_acceleration_mps2 = self._lead_estimator.update(lead, speed_mps)
        risk = assess_collision_risk(observation, parameters, lead_acceleration_mps2)

        # State transition.
        state = self._state
        if state is ControllerState.EMERGENCY_BRAKING:
            if speed_mps <= parameters.standstill_speed_mps:
                state = ControllerState.STOPPED
            elif aeb_releases(risk):
                state = _normal_state(state, speed_mps, acc, lead, parameters)
        elif aeb_triggers(risk, speed_mps, parameters):
            state = ControllerState.EMERGENCY_BRAKING
        else:
            state = _normal_state(state, speed_mps, acc, lead, parameters)

        # Arbitration and limits.
        if state is ControllerState.EMERGENCY_BRAKING:
            requested_mps2 = -parameters.aeb_deceleration_mps2
            command_mps2 = requested_mps2  # emergency exception: no jerk limit
        else:
            if state is ControllerState.STOPPED:
                requested_mps2 = -parameters.standstill_hold_deceleration_mps2
            else:
                requested_mps2 = acc.acceleration_mps2
            command_mps2 = limit_jerk(
                requested_mps2,
                self._previous_command_mps2,
                parameters.max_jerk_mps3,
                self._control_period_s,
            )
        command_mps2 = clip_command(
            command_mps2, parameters.aeb_deceleration_mps2, parameters.max_acceleration_mps2
        )

        self._state = state
        self._previous_command_mps2 = command_mps2
        self._status = ControllerStatus(
            state=state,
            acc_request_mps2=acc.acceleration_mps2,
            requested_acceleration_mps2=requested_mps2,
            aeb_active=state is ControllerState.EMERGENCY_BRAKING,
            perceived_ttc_s=None if risk is None else risk.ttc_s,
            estimated_lead_acceleration_mps2=None if lead is None else lead_acceleration_mps2,
        )
        return ControllerAction(acceleration_mps2=command_mps2)

    def status(self) -> ControllerStatus | None:
        """Return the status behind the last command, or ``None`` before the first."""
        return self._status


def _normal_state(
    previous: ControllerState,
    speed_mps: float,
    acc: AccRequest,
    lead: LeadInput | None,
    parameters: ControllerParameters,
) -> ControllerState:
    """Return STOPPED, FOLLOWING or FREE_DRIVING (transition rules 2 and 3)."""
    if previous is ControllerState.STOPPED:
        path_clear = lead is None or lead.relative_speed_mps > 0.0
        if acc.acceleration_mps2 < parameters.drive_off_acceleration_mps2 or not path_clear:
            return ControllerState.STOPPED
    elif speed_mps <= parameters.standstill_speed_mps and acc.acceleration_mps2 <= 0.0:
        return ControllerState.STOPPED
    return ControllerState.FOLLOWING if acc.lead_constrains else ControllerState.FREE_DRIVING
