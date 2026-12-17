"""Plain-text and Markdown formatting of safety evaluations, for reports and the CLI.

Formatting only: every number shown comes from a :class:`SafetyEvaluation`.
"""

from collections.abc import Sequence
from typing import Final

from autotrace_ai.ground_truth.evaluation import (
    MetricStatus,
    MetricValue,
    SafetyEvaluation,
    SafetyMetricResult,
    SafetyMetrics,
)

METRIC_LABELS: Final[tuple[tuple[str, str], ...]] = (
    ("min_distance", "min clearance"),
    ("min_time_to_collision", "min TTC"),
    ("min_time_headway", "min headway"),
    ("max_brake_response_time", "max brake response"),
    ("max_deceleration", "max deceleration"),
    ("max_jerk", "max |jerk|"),
    ("time_below_critical_ttc", "time below critical TTC"),
)
"""Field of :class:`SafetyMetrics` and its short label, in report order."""


def format_metric(metric: MetricValue, *, with_time: bool = True) -> str:
    """Return a metric as short text, for example ``1.23 s at 6.40 s (lead)``."""
    if metric.status is MetricStatus.INVALID:
        return "invalid"
    if metric.status is MetricStatus.NOT_APPLICABLE or metric.value is None:
        return "n/a"
    text = f"{metric.value:.2f} {metric.unit.value}"
    if metric.status is MetricStatus.LOWER_BOUND:
        text = ">= " + text
    if with_time and metric.time_s is not None:
        text += f" at {metric.time_s:.2f} s"
    if with_time and metric.actor_id is not None:
        text += f" ({metric.actor_id})"
    return text


def metric_lines(metrics: SafetyMetrics) -> list[tuple[str, str]]:
    """Return ``(label, text)`` for the collision and every metric."""
    collision = (
        f"yes, at {metrics.collision_time_s:.2f} s with {metrics.collision_actor_id}"
        if metrics.collision_time_s is not None
        else "no"
    )
    lines = [("collision", collision)]
    lines.extend(
        (label, format_metric(getattr(metrics, field_name))) for field_name, label in METRIC_LABELS
    )
    return lines


def format_requirement(result: SafetyMetricResult) -> str:
    """Return one requirement outcome as a line of text."""
    limit = ""
    if result.threshold is not None and result.unit is not None:
        sign = "<=" if result.metric.is_upper_limit else ">="
        limit = f" {sign} {result.threshold:g} {result.unit.value}"
    text = f"{result.requirement_id} {result.metric.value}{limit}: {result.status.value.upper()}"
    if result.first_violation_time_s is not None:
        text += f" from {result.first_violation_time_s:.2f} s"
        if result.actor_id is not None:
            text += f" ({result.actor_id})"
    if result.note:
        text += f"; {result.note}"
    return text


def markdown_table(rows: Sequence[tuple[str, SafetyEvaluation]]) -> str:
    """Return a Markdown table with one run per row: verdict, collision and metrics."""
    header = ["run", "verdict", "collision", *(label for _, label in METRIC_LABELS)]
    lines = ["| " + " | ".join(header) + " |", "|" + "---|" * len(header)]
    for name, evaluation in rows:
        metrics = evaluation.metrics
        if metrics is None:
            cells = ["-"] * (1 + len(METRIC_LABELS))
        else:
            collision = (
                f"{metrics.collision_time_s:.2f} s"
                if metrics.collision_time_s is not None
                else "no"
            )
            cells = [
                collision,
                *(
                    format_metric(getattr(metrics, field_name), with_time=False)
                    for field_name, _ in METRIC_LABELS
                ),
            ]
        lines.append("| " + " | ".join([name, evaluation.verdict.value.upper(), *cells]) + " |")
    return "\n".join(lines)
