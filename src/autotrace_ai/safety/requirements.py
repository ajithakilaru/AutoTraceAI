"""Judging one safety requirement against the metrics of a run.

Rules:

* ``no_collision`` is violated at the collision time.
* A ``min_*`` requirement is violated at the first sample whose value is below the
  threshold; a ``max_*`` requirement at the first moment its quantity exceeds it. A
  value exactly at the threshold satisfies the requirement.
* For the brake response time, the violation time is the stimulus plus the threshold:
  the moment the allowed time ran out. For the time below the critical TTC, it is the
  moment the accumulated time passed the threshold.
* Simulation times lie on a grid of physics steps, so for the two metrics that measure
  time on that grid (brake response time and time below the critical TTC) a difference
  below :data:`TIME_TOLERANCE_S` from the threshold counts as equal. Rounding of the
  grid times then cannot create a violation.
* An invalid metric makes the requirement ``undetermined``. A lower bound that does not
  exceed the threshold is ``undetermined`` too. Neither ever counts as satisfied.
* A metric that is not applicable (the situation never arose, on complete data)
  satisfies the requirement, and the result says so in its note.
"""

from typing import Any, Final

from autotrace_ai.ground_truth.evaluation import (
    MetricStatus,
    RequirementStatus,
    SafetyMetricResult,
    SafetyMetrics,
)
from autotrace_ai.safety.metrics import (
    brake_responses,
    critical_exposure_intervals,
    deceleration_series,
    jerk_series,
    time_headway_series,
    time_to_collision_series,
)
from autotrace_ai.safety.series import SafetySeries
from autotrace_ai.schemas.safety import SafetyEvaluationConfig, SafetyMetric, SafetyRequirement

TIME_TOLERANCE_S: Final = 1e-9
"""Differences of grid times below this are rounding, not a violation."""


def _first_below(
    series: SafetySeries, values: tuple[float | None, ...], threshold: float
) -> tuple[float, str | None] | None:
    for k, value in enumerate(values):
        if value is not None and value < threshold:
            return series.time_s[k], series.target_id[k]
    return None


def _first_above(
    series: SafetySeries, values: tuple[float | None, ...], threshold: float
) -> tuple[float, str | None] | None:
    for k, value in enumerate(values):
        if value is not None and value > threshold:
            return series.time_s[k], None
    return None


def first_violation(
    metric: SafetyMetric,
    threshold: float,
    series: SafetySeries,
    config: SafetyEvaluationConfig,
) -> tuple[float, str | None] | None:
    """Return when, and with which vehicle, a limit on ``metric`` is first broken.

    Args:
        metric: Any metric except ``no_collision``.
        threshold: The requirement's limit.
        series: A valid series.
        config: Oracle settings.

    Returns:
        The time and the other vehicle involved (``None`` if none), or ``None`` if the
        limit is never broken.
    """
    if metric is SafetyMetric.MIN_DISTANCE:
        return _first_below(series, series.distance_m, threshold)
    if metric is SafetyMetric.MIN_TIME_TO_COLLISION:
        return _first_below(series, time_to_collision_series(series, config), threshold)
    if metric is SafetyMetric.MIN_TIME_HEADWAY:
        return _first_below(series, time_headway_series(series, config), threshold)
    if metric is SafetyMetric.MAX_DECELERATION:
        return _first_above(series, deceleration_series(series), threshold)
    if metric is SafetyMetric.MAX_JERK:
        magnitudes = tuple(None if j is None else abs(j) for j in jerk_series(series))
        return _first_above(series, magnitudes, threshold)
    if metric is SafetyMetric.MAX_BRAKE_RESPONSE_TIME:
        late = [
            (response.stimulus_time_s + threshold, response.actor_id)
            for response in brake_responses(series, config)
            if response.duration_s > threshold + TIME_TOLERANCE_S
        ]
        return min(late, key=lambda item: item[0]) if late else None
    if metric is SafetyMetric.MAX_TIME_BELOW_CRITICAL_TTC:
        accumulated_s = 0.0
        for start_s, end_s in critical_exposure_intervals(series, config):
            if accumulated_s + (end_s - start_s) > threshold + TIME_TOLERANCE_S:
                return start_s + max(0.0, threshold - accumulated_s), None
            accumulated_s += end_s - start_s
        return None
    raise ValueError(f"{metric.value} has no threshold")


def judge(
    requirement: SafetyRequirement,
    series: SafetySeries,
    metrics: SafetyMetrics,
    config: SafetyEvaluationConfig,
) -> SafetyMetricResult:
    """Return the outcome of ``requirement`` for a run with a valid ``series``."""
    if requirement.metric is SafetyMetric.NO_COLLISION:
        if metrics.collision:
            return SafetyMetricResult(
                requirement_id=requirement.requirement_id,
                metric=requirement.metric,
                status=RequirementStatus.VIOLATED,
                first_violation_time_s=metrics.collision_time_s,
                actor_id=metrics.collision_actor_id,
            )
        return SafetyMetricResult(
            requirement_id=requirement.requirement_id,
            metric=requirement.metric,
            status=RequirementStatus.SATISFIED,
        )

    metric_value = metrics.value_of(requirement.metric)
    threshold = requirement.threshold
    if threshold is None:  # pragma: no cover - SafetyRequirement guarantees a threshold
        raise ValueError(f"{requirement.requirement_id} has no threshold")

    def result(status: RequirementStatus, **details: Any) -> SafetyMetricResult:
        return SafetyMetricResult(
            requirement_id=requirement.requirement_id,
            metric=requirement.metric,
            threshold=threshold,
            unit=metric_value.unit,
            value=metric_value.value,
            status=status,
            **details,
        )

    if metric_value.status is MetricStatus.INVALID:
        return result(RequirementStatus.UNDETERMINED, note=metric_value.note)
    if metric_value.status is MetricStatus.NOT_APPLICABLE:
        return result(
            RequirementStatus.SATISFIED, note=f"not applicable: {metric_value.note}"[:300]
        )
    violation = first_violation(requirement.metric, threshold, series, config)
    if violation is not None:
        return result(
            RequirementStatus.VIOLATED,
            first_violation_time_s=violation[0],
            actor_id=violation[1],
        )
    if metric_value.status is MetricStatus.LOWER_BOUND:
        return result(
            RequirementStatus.UNDETERMINED,
            note=f"only a lower bound is known: {metric_value.note}"[:300],
        )
    return result(RequirementStatus.SATISFIED)
