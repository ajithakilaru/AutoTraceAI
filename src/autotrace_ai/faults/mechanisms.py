"""The synthetic fault mechanisms F01 to F03, one per vehicle component.

Each mechanism perturbs one signal path from its activation time on and passes
everything else through unchanged. They are research constructs for creating
diagnosable failures in simulation, not models of real component failures. Exact
semantics and the reasons for them are in ``docs/faults.md``.
"""

import math
from typing import Final

from autotrace_ai.faults.buffers import TIME_TOLERANCE_S, DelayLine
from autotrace_ai.schemas.intervention import Component
from autotrace_ai.schemas.telemetry import ControllerAction, VehicleObservation

MAX_OBSERVED_DISTANCE_M: Final = 500.0
"""Upper limit of ``VehicleObservation.lead_distance_m``; a biased distance is clipped to it."""


def _is_active(time_s: float, activation_time_s: float) -> bool:
    return time_s >= activation_time_s - TIME_TOLERANCE_S


def _check_activation(activation_time_s: float) -> None:
    if not (math.isfinite(activation_time_s) and activation_time_s >= 0.0):
        raise ValueError("activation_time_s must be non-negative and finite")


class BrakingResponseDelay:
    """F01: braking commands take effect ``delay_s`` late.

    The longitudinal command ``a`` is split into a drive part ``max(a, 0)`` and a brake
    part ``min(a, 0)``. The drive part reaches the vehicle at once; the brake part
    passes through a :class:`DelayLine`. The applied acceleration is their sum, so
    when braking starts the throttle is released at once and the vehicle coasts until
    the brake arrives, and a released brake keeps acting for ``delay_s``. Steering is
    not affected.

    Args:
        delay_s: Brake latency, positive.
        activation_time_s: Time from which the latency exists.
    """

    component: Final = Component.BRAKE_ACTUATION

    def __init__(self, delay_s: float, activation_time_s: float) -> None:
        _check_activation(activation_time_s)
        self._brake = DelayLine[float](delay_s, activation_time_s)

    def reset(self) -> None:
        """Empty the brake buffer."""
        self._brake.reset()

    def apply(self, action: ControllerAction, time_s: float) -> ControllerAction:
        """Return the command that reaches the vehicle at ``time_s``."""
        commanded = action.acceleration_mps2
        self._brake.push(time_s, min(commanded, 0.0))
        applied = max(commanded, 0.0) + self._brake.read(time_s)
        if applied == commanded:
            return action
        return action.model_copy(update={"acceleration_mps2": applied})


class DistanceObservationBias:
    """F02: a constant offset ``bias_m`` is added to the observed gap to the lead.

    Positive bias makes the lead look farther away. The result is clipped to
    [0, 500] m, the range of the observation schema. Detection itself is not changed:
    without a lead there is nothing to bias, and the bias does not create or hide a lead.

    Args:
        bias_m: Offset in metres, not zero.
        activation_time_s: Time from which the offset is added.
    """

    component: Final = Component.DISTANCE_SENSING

    def __init__(self, bias_m: float, activation_time_s: float) -> None:
        if not math.isfinite(bias_m) or bias_m == 0.0:
            raise ValueError("bias_m must be finite and not zero")
        _check_activation(activation_time_s)
        self._bias_m = bias_m
        self._activation_time_s = activation_time_s

    def reset(self) -> None:
        """Nothing to clear: the bias has no memory."""

    def apply(self, observation: VehicleObservation, time_s: float) -> VehicleObservation:
        """Return ``observation`` with the biased gap, once active."""
        distance_m = observation.lead_distance_m
        if distance_m is None or not _is_active(time_s, self._activation_time_s):
            return observation
        biased_m = min(MAX_OBSERVED_DISTANCE_M, max(0.0, distance_m + self._bias_m))
        return observation.model_copy(update={"lead_distance_m": biased_m})


class RelativeSpeedObservationDelay:
    """F03: the observed relative speed of the lead is ``delay_s`` old.

    The relative speed passes through a :class:`DelayLine`; the gap and the ego speed
    are current. The line holds one *track*: when the lead is lost the line is emptied,
    and on reacquisition a new track starts. The first measurement of a track is
    delivered at once and held until delayed values arrive (the initialisation rule
    of the delay line). A different vehicle that becomes the lead without a gap in
    detection, for example by cutting in, continues the same track, so for
    ``delay_s`` the controller sees the previous lead's relative speed.

    Args:
        delay_s: Latency of the relative speed, positive.
        activation_time_s: Time from which the latency exists.
    """

    component: Final = Component.RELATIVE_SPEED_SENSING

    def __init__(self, delay_s: float, activation_time_s: float) -> None:
        _check_activation(activation_time_s)
        self._relative_speed = DelayLine[float](delay_s, activation_time_s)

    def reset(self) -> None:
        """Empty the relative speed buffer."""
        self._relative_speed.reset()

    def apply(self, observation: VehicleObservation, time_s: float) -> VehicleObservation:
        """Return ``observation`` with the delayed relative speed."""
        relative_speed_mps = observation.lead_relative_speed_mps
        if relative_speed_mps is None:
            self._relative_speed.reset()  # track lost: the next detection starts a new one
            return observation
        self._relative_speed.push(time_s, relative_speed_mps)
        delivered_mps = self._relative_speed.read(time_s)
        if delivered_mps == relative_speed_mps:
            return observation
        return observation.model_copy(update={"lead_relative_speed_mps": delivered_mps})
