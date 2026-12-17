"""Acceleration, braking and jerk constraints on the final command.

Every command is first clipped to its source's own limits (ACC: ``[-b_acc, a_max]``;
AEB: ``-b_aeb``; standstill hold: ``-b_hold``). Then the change from the previous
command is limited to ``j_max * T`` (max_jerk_mps3 times the control period)::

    a_k = clip(a_requested, a_{k-1} - j_max * T, a_{k-1} + j_max * T)

Emergency braking exception: while AEB is active the jerk limit is not applied, so the
full AEB deceleration is commanded in the first control step. When AEB releases, the
jerk limit applies again, so braking is reduced gradually from the AEB level.
"""


def limit_jerk(
    requested_mps2: float, previous_mps2: float, max_jerk_mps3: float, control_period_s: float
) -> float:
    """Return ``requested_mps2`` limited to a change of ``max_jerk_mps3 * control_period_s``."""
    max_change_mps2 = max_jerk_mps3 * control_period_s
    return min(
        max(requested_mps2, previous_mps2 - max_change_mps2), previous_mps2 + max_change_mps2
    )


def clip_command(
    command_mps2: float, max_deceleration_mps2: float, max_acceleration_mps2: float
) -> float:
    """Return ``command_mps2`` clipped to ``[-max_deceleration_mps2, max_acceleration_mps2]``."""
    return min(max(command_mps2, -max_deceleration_mps2), max_acceleration_mps2)
