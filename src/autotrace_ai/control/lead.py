"""The lead-vehicle inputs of the controller: plausibility check and acceleration estimate."""

from dataclasses import dataclass
from typing import Final

from autotrace_ai.schemas.telemetry import VehicleObservation

LEAD_SWITCH_TOLERANCE_M: Final = 1.0
"""Largest difference between the observed and the expected change of the gap over one
control period for the lead to count as the same vehicle. A larger jump (for example a
vehicle cutting in) restarts the acceleration estimate."""


@dataclass(frozen=True)
class LeadInput:
    """Perceived lead vehicle, as the control laws use it.

    Attributes:
        gap_m: Bumper-to-bumper gap, at least 0.
        relative_speed_mps: Lead speed minus ego speed; negative while closing.
            Never below ``-ego_speed``, see :func:`lead_input`.
    """

    gap_m: float
    relative_speed_mps: float

    @property
    def closing_speed_mps(self) -> float:
        """Speed at which the gap shrinks; 0 when it does not shrink."""
        return max(0.0, -self.relative_speed_mps)


def lead_input(observation: VehicleObservation) -> LeadInput | None:
    """Return the lead inputs of ``observation``, or ``None`` if no lead is detected.

    Plausibility check: vehicles on this road never drive backwards, so a relative
    speed below ``-ego_speed`` (which would imply a reversing lead) is clamped to
    ``-ego_speed``, a stationary lead. Malformed observations (missing values, NaN,
    negative gaps) are already rejected when the observation is created.
    """
    if not observation.lead_detected:
        return None
    gap_m = observation.lead_distance_m
    relative_speed_mps = observation.lead_relative_speed_mps
    if gap_m is None or relative_speed_mps is None:  # excluded by the schema
        raise ValueError("a detected lead needs a distance and a relative speed")
    return LeadInput(
        gap_m=gap_m,
        relative_speed_mps=max(relative_speed_mps, -observation.ego_speed_mps),
    )


class LeadAccelerationEstimator:
    """Estimates the lead's acceleration from two consecutive observations.

    With lead speed ``v_lead = v_ego + dv`` from the observation::

        a_lead_k = (v_lead_k - v_lead_{k-1}) / T

    The estimate is 0 at the first observation of a lead, and whenever the gap changes
    by more than :data:`LEAD_SWITCH_TOLERANCE_M` from what the relative speeds predict,
    which indicates a different vehicle. It is a plain difference without filtering, so
    it passes perception errors straight through; that sensitivity is deliberate and
    documented in ``docs/controllers.md``.

    Args:
        control_period_s: Time between two observations ``T``.
    """

    def __init__(self, control_period_s: float) -> None:
        self._control_period_s = control_period_s
        self._previous: tuple[LeadInput, float] | None = None

    def update(self, lead: LeadInput | None, ego_speed_mps: float) -> float:
        """Return the lead acceleration estimate for this step, in m/s²."""
        if lead is None:
            self._previous = None
            return 0.0
        lead_speed_mps = ego_speed_mps + lead.relative_speed_mps
        estimate_mps2 = 0.0
        if self._previous is not None:
            previous_lead, previous_lead_speed_mps = self._previous
            mean_relative_speed_mps = (
                previous_lead.relative_speed_mps + lead.relative_speed_mps
            ) / 2
            expected_gap_m = previous_lead.gap_m + mean_relative_speed_mps * self._control_period_s
            if abs(lead.gap_m - expected_gap_m) <= LEAD_SWITCH_TOLERANCE_M:
                estimate_mps2 = (lead_speed_mps - previous_lead_speed_mps) / self._control_period_s
        self._previous = (lead, lead_speed_mps)
        return estimate_mps2
