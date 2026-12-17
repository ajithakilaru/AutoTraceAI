"""Adaptive cruise control law: speed control, and gap control when a lead constrains.

With ego speed ``v``, set speed ``v_set``, perceived gap ``d`` and relative speed
``dv`` (lead minus ego)::

    a_cruise  = k_v * (v_set - v)
    d_desired = d_0 + h * v
    a_follow  = k_d * (d - d_desired) + k_dv * dv
    a_acc     = clip(min(a_cruise, a_follow), -b_acc, a_max)

The lead constrains the ego (state FOLLOWING) when ``a_follow <= a_cruise``. Without
a lead, ``a_acc`` is the clipped cruise term. Symbols map to ``ControllerParameters``:
``k_v`` speed_gain_per_s, ``k_d`` gap_gain_per_s2, ``k_dv`` relative_speed_gain_per_s,
``h`` time_headway_s, ``d_0`` standstill_distance_m, ``a_max`` max_acceleration_mps2,
``b_acc`` max_deceleration_mps2.
"""

from dataclasses import dataclass

from autotrace_ai.control.lead import lead_input
from autotrace_ai.schemas.scenario import ControllerParameters
from autotrace_ai.schemas.telemetry import VehicleObservation


@dataclass(frozen=True)
class AccRequest:
    """Output of the ACC law.

    Attributes:
        acceleration_mps2: Request within the ACC limits ``[-b_acc, a_max]``.
        lead_constrains: Whether the gap law, not the cruise law, set the request.
        desired_gap_m: ``d_0 + h * v``, or ``None`` without a lead.
    """

    acceleration_mps2: float
    lead_constrains: bool
    desired_gap_m: float | None


def desired_gap_m(ego_speed_mps: float, parameters: ControllerParameters) -> float:
    """Return the desired bumper-to-bumper gap ``d_0 + h * v``."""
    return parameters.standstill_distance_m + parameters.time_headway_s * ego_speed_mps


def acc_request(
    observation: VehicleObservation, desired_speed_mps: float, parameters: ControllerParameters
) -> AccRequest:
    """Return the ACC request for ``observation``."""
    speed_mps = observation.ego_speed_mps
    request_mps2 = parameters.speed_gain_per_s * (desired_speed_mps - speed_mps)
    lead_constrains = False
    gap_target_m: float | None = None
    lead = lead_input(observation)
    if lead is not None:
        gap_target_m = desired_gap_m(speed_mps, parameters)
        follow_mps2 = (
            parameters.gap_gain_per_s2 * (lead.gap_m - gap_target_m)
            + parameters.relative_speed_gain_per_s * lead.relative_speed_mps
        )
        if follow_mps2 <= request_mps2:
            request_mps2 = follow_mps2
            lead_constrains = True
    limited_mps2 = min(
        max(request_mps2, -parameters.max_deceleration_mps2), parameters.max_acceleration_mps2
    )
    return AccRequest(limited_mps2, lead_constrains, gap_target_m)
