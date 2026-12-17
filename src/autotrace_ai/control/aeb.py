"""Autonomous emergency braking supervisor: deterministic collision-risk conditions.

With perceived gap ``d``, closing speed ``v_c = max(0, -dv)``, ego speed ``v``, lead
speed ``v_lead = v + dv`` and the estimated lead deceleration ``b_lead`` (from
:class:`~autotrace_ai.control.lead.LeadAccelerationEstimator`), and only when the lead
closes faster than ``v_c_min`` (aeb_min_closing_speed_mps)::

    d_use    = d - d_margin
    ttc      = d / v_c
    a_const  = v_c**2 / (2 * d_use)                         lead keeps its speed
    a_stop   = v**2 / (2 * (d_use + v_lead**2 / (2 * b_lead)))   lead brakes to a stop
    a_need   = max(a_const, a_stop)        (a_stop only if b_lead > 0; infinite if d_use <= 0)

``a_need`` approximates the constant deceleration that keeps the gap from falling below
the margin ``d_margin`` (aeb_distance_margin_m). ``a_const`` is exact for a lead at
constant speed, ``a_stop`` for a lead that stops before the ego; taking the larger of
the two errs on the side of braking.

AEB triggers when, at the same step, AEB is enabled, a lead is detected, the ego is
moving (speed above standstill_speed_mps), ``v_c > v_c_min`` and
``ttc <= aeb_ttc_threshold_s`` or ``a_need >= aeb_trigger_deceleration_mps2``.

Once active, AEB stays active until the lead is lost, the gap stops closing
(``v_c <= 0``) or the ego stops. The release condition is weaker than the trigger
condition, which gives hysteresis: AEB does not toggle while the risk is borderline.
"""

import math
from dataclasses import dataclass

from autotrace_ai.control.lead import lead_input
from autotrace_ai.schemas.scenario import ControllerParameters
from autotrace_ai.schemas.telemetry import VehicleObservation


@dataclass(frozen=True)
class CollisionRisk:
    """Collision risk with the perceived lead.

    Attributes:
        closing_speed_mps: ``v_c``, at least 0.
        ttc_s: Time-to-collision, or ``None`` unless the lead closes faster than the
            AEB minimum closing speed.
        required_deceleration_mps2: ``a_need``; 0 unless the lead closes faster than
            the minimum closing speed, ``math.inf`` once the margin is used up.
    """

    closing_speed_mps: float
    ttc_s: float | None
    required_deceleration_mps2: float


def assess_collision_risk(
    observation: VehicleObservation,
    parameters: ControllerParameters,
    lead_acceleration_mps2: float = 0.0,
) -> CollisionRisk | None:
    """Return the collision risk with the lead, or ``None`` if no lead is detected.

    Args:
        observation: The current observation.
        parameters: Controller tuning.
        lead_acceleration_mps2: Estimated lead acceleration; negative while braking.
            Only braking is used.
    """
    lead = lead_input(observation)
    if lead is None:
        return None
    closing_mps = lead.closing_speed_mps
    if closing_mps <= parameters.aeb_min_closing_speed_mps:
        return CollisionRisk(closing_mps, None, 0.0)
    usable_gap_m = lead.gap_m - parameters.aeb_distance_margin_m
    ttc_s = lead.gap_m / closing_mps
    if usable_gap_m <= 0.0:
        return CollisionRisk(closing_mps, ttc_s, math.inf)
    required_mps2 = closing_mps**2 / (2.0 * usable_gap_m)
    lead_deceleration_mps2 = -lead_acceleration_mps2
    if lead_deceleration_mps2 > 0.0:
        lead_speed_mps = observation.ego_speed_mps + lead.relative_speed_mps
        lead_stop_m = lead_speed_mps**2 / (2.0 * lead_deceleration_mps2)
        stop_mps2 = observation.ego_speed_mps**2 / (2.0 * (usable_gap_m + lead_stop_m))
        required_mps2 = max(required_mps2, stop_mps2)
    return CollisionRisk(closing_mps, ttc_s, required_mps2)


def aeb_triggers(
    risk: CollisionRisk | None, ego_speed_mps: float, parameters: ControllerParameters
) -> bool:
    """Return whether AEB must start braking at this step."""
    if not parameters.aeb_enabled or risk is None or risk.ttc_s is None:
        return False
    if ego_speed_mps <= parameters.standstill_speed_mps:
        return False
    return (
        risk.ttc_s <= parameters.aeb_ttc_threshold_s
        or risk.required_deceleration_mps2 >= parameters.aeb_trigger_deceleration_mps2
    )


def aeb_releases(risk: CollisionRisk | None) -> bool:
    """Return whether active AEB may stop braking: lead lost or the gap no longer closes."""
    return risk is None or risk.closing_speed_mps <= 0.0
