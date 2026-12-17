"""Trace plots of a telemetry table, with the safety oracle's view of the run.

Six panels share the time axis, each with one y-scale: speeds; true and observed
distance; true and observed relative velocity; time-to-collision with the critical
value; requested, applied and actual acceleration; controller state. Scripted scenario
events, AEB activity, requirement violations and the collision are marked on every
panel. The figure is a static PNG drawn with matplotlib's Agg backend.

The plot shows true values next to observed ones, so it is ground truth, like the table.
"""

import math
from collections.abc import Sequence
from pathlib import Path
from typing import TYPE_CHECKING, Final

from autotrace_ai.ground_truth.evaluation import SafetyEvaluation
from autotrace_ai.ground_truth.telemetry import TelemetryTable
from autotrace_ai.safety.metrics import time_to_collision_series
from autotrace_ai.safety.series import SafetySeries
from autotrace_ai.schemas.safety import SafetyEvaluationConfig, SafetyMetric, SafetyRequirement
from autotrace_ai.simulation.plots import (
    _AEB_BAND,
    _AXIS,
    _GRID,
    _INK,
    _INK_SECONDARY,
    _REFERENCE,
    _SERIES,
    _STATE_ORDER,
    _legend,
    _set_style,
    _spans,
    _state_axis,
)

if TYPE_CHECKING:
    from matplotlib.axes import Axes

_VIOLATION: Final = "#d63a3a"  # status: critical, always labelled in the subtitle
_EXPOSURE_BAND: Final = "#fbe3e3"
_EVENT: Final = "#b0b0b0"
TTC_DISPLAY_LIMIT_S: Final = 10.0
"""Largest time-to-collision drawn; larger values are cut off at the top of the panel."""


def _nan(values: Sequence[float | None]) -> list[float]:
    return [math.nan if value is None else value for value in values]


def _thresholds(requirements: Sequence[SafetyRequirement], metric: SafetyMetric) -> list[float]:
    return [r.threshold for r in requirements if r.metric is metric and r.threshold is not None]


def _style_axis(ax: "Axes") -> None:
    ax.set_facecolor("white")
    ax.grid(axis="y", color=_GRID, linewidth=0.8)
    ax.set_axisbelow(True)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)


def plot_telemetry(
    table: TelemetryTable,
    path: Path,
    *,
    title: str,
    evaluation: SafetyEvaluation | None = None,
    requirements: Sequence[SafetyRequirement] = (),
    config: SafetyEvaluationConfig | None = None,
    subtitle: str = "",
) -> None:
    """Write a six-panel trace plot of ``table`` to ``path`` as PNG.

    Args:
        table: The run's telemetry.
        path: Output file; parent folders are created.
        title: Figure title.
        evaluation: The run's safety evaluation; its verdict and violations are marked.
        requirements: Requirements whose thresholds are drawn as reference lines.
        config: Oracle settings, for the time-to-collision and its critical value; the
            defaults if ``None``.
        subtitle: Extra line under the title, for example the scenario and seed.
    """
    import matplotlib

    matplotlib.use("Agg")
    from matplotlib import pyplot as plt

    settings = config or SafetyEvaluationConfig()
    rows = table.rows
    times_s = [row.time_s for row in rows]
    series = SafetySeries.from_table(table)
    ttc = [
        math.nan if value is None else min(value, TTC_DISPLAY_LIMIT_S)
        for value in time_to_collision_series(series, settings)
    ]
    aeb = [bool(row.aeb_active) for row in rows]
    exposure = [not math.isnan(value) and value < settings.critical_ttc_s for value in ttc[:-1]] + [
        False
    ]
    event_times = sorted({row.time_s for row in rows if row.events_started})
    violations = (
        []
        if evaluation is None
        else sorted(
            {
                result.first_violation_time_s
                for result in evaluation.requirement_results
                if result.first_violation_time_s is not None
            }
        )
    )
    collision_s = rows[-1].time_s if rows[-1].collision else None

    _set_style()
    figure, axes = plt.subplots(
        6,
        1,
        figsize=(9, 13),
        sharex=True,
        gridspec_kw={"height_ratios": [2.4, 2.4, 2.2, 2.2, 2.4, 1.3]},
    )
    speed_ax, distance_ax, relative_ax, ttc_ax, accel_ax, state_ax = axes
    for ax in axes:
        _style_axis(ax)
        for start, end in _spans(times_s, aeb, table.sampling_period_s):
            ax.axvspan(start, end, color=_AEB_BAND, linewidth=0, zorder=0)
        for time_s in event_times:
            ax.axvline(time_s, color=_EVENT, linewidth=0.8, linestyle=(0, (2, 2)), zorder=1)
        for time_s in violations:
            ax.axvline(time_s, color=_VIOLATION, linewidth=1.0, linestyle="--", zorder=2)
        if collision_s is not None:
            ax.axvline(collision_s, color=_INK, linewidth=1.0, linestyle=":", zorder=2)

    speed_ax.plot(
        times_s,
        [r.ego_speed_mps for r in rows],
        color=_SERIES[0],
        linewidth=1.8,
        label="ego (true)",
    )
    speed_ax.plot(
        times_s,
        _nan([r.target_speed_mps for r in rows]),
        color=_SERIES[1],
        linewidth=1.8,
        label="target (true)",
    )
    speed_ax.set_ylabel("speed (m/s)")
    speed_ax.set_ylim(bottom=0)

    distance_ax.plot(
        times_s,
        _nan([r.true_distance_m for r in rows]),
        color=_SERIES[0],
        linewidth=1.8,
        label="clearance to target (true)",
    )
    distance_ax.plot(
        times_s,
        _nan([r.observed_distance_m for r in rows]),
        color=_SERIES[1],
        linewidth=1.3,
        linestyle="--",
        label="gap to lead (observed)",
    )
    for threshold in _thresholds(requirements, SafetyMetric.MIN_DISTANCE):
        distance_ax.axhline(
            threshold,
            color=_REFERENCE,
            linewidth=1.0,
            linestyle="--",
            label=f"requirement {threshold:g} m",
        )
    distance_ax.set_ylabel("distance (m)")
    distance_ax.set_ylim(bottom=min(0.0, *[r.true_distance_m or 0.0 for r in rows]))

    relative_ax.plot(
        times_s,
        _nan([r.true_relative_velocity_mps for r in rows]),
        color=_SERIES[0],
        linewidth=1.8,
        label="target (true)",
    )
    relative_ax.plot(
        times_s,
        _nan([r.observed_relative_velocity_mps for r in rows]),
        color=_SERIES[1],
        linewidth=1.3,
        linestyle="--",
        label="lead (observed)",
    )
    relative_ax.axhline(0.0, color=_AXIS, linewidth=0.8)
    relative_ax.set_ylabel("rel. velocity (m/s)")

    for start, end in _spans(times_s, exposure, table.sampling_period_s):
        ttc_ax.axvspan(start, end, color=_EXPOSURE_BAND, linewidth=0, zorder=0)
    ttc_ax.plot(times_s, ttc, color=_SERIES[0], linewidth=1.8, label="TTC to target (true)")
    ttc_ax.axhline(
        settings.critical_ttc_s,
        color=_REFERENCE,
        linewidth=1.0,
        linestyle="--",
        label=f"critical TTC {settings.critical_ttc_s:g} s",
    )
    for threshold in _thresholds(requirements, SafetyMetric.MIN_TIME_TO_COLLISION):
        if threshold != settings.critical_ttc_s:
            ttc_ax.axhline(
                threshold,
                color=_REFERENCE,
                linewidth=1.0,
                linestyle=":",
                label=f"requirement {threshold:g} s",
            )
    ttc_ax.set_ylabel("TTC (s)")
    ttc_ax.set_ylim(0.0, TTC_DISPLAY_LIMIT_S)

    accel_ax.plot(
        times_s,
        [r.requested_acceleration_mps2 for r in rows],
        color=_SERIES[0],
        linewidth=1.6,
        drawstyle="steps-post",
        label="requested",
    )
    applied = _nan([r.applied_acceleration_mps2 for r in rows])
    requested = [r.requested_acceleration_mps2 for r in rows]
    if any(not math.isnan(a) and a != b for a, b in zip(applied, requested, strict=True)):
        accel_ax.plot(
            times_s,
            applied,
            color=_SERIES[1],
            linewidth=1.3,
            linestyle="--",
            drawstyle="steps-post",
            label="applied (after fault layer)",
        )
    accel_ax.plot(
        times_s,
        [r.ego_acceleration_mps2 for r in rows],
        color=_SERIES[2],
        linewidth=1.4,
        label="actual (true)",
    )
    accel_ax.axhline(0.0, color=_AXIS, linewidth=0.8)
    accel_ax.set_ylabel("acceleration (m/s²)")

    levels = [
        math.nan
        if row.controller_state is None
        else float(_STATE_ORDER.index(row.controller_state))
        for row in rows
    ]
    if not all(math.isnan(level) for level in levels):
        state_ax.plot(times_s, levels, color=_INK, linewidth=1.6, drawstyle="steps-post")
    _state_axis(state_ax)
    state_ax.set_xlim(0.0, times_s[-1])

    for ax in (speed_ax, distance_ax, relative_ax, ttc_ax, accel_ax):
        _legend(ax)

    notes = ["grey dashed: scripted event"]
    if any(aeb):
        notes.append("grey band: AEB active")
    if any(exposure):
        notes.append("pink band: TTC below critical")
    if violations:
        notes.append("red dashed: first violation of a requirement")
    if collision_s is not None:
        notes.append(f"dotted: collision at {collision_s:.2f} s")
    heading = title
    if evaluation is not None:
        heading += f": {evaluation.verdict.value.upper()}"
    figure.suptitle(heading, x=0.06, y=0.99, ha="left", fontsize=12, color=_INK)
    lines = [line for line in (subtitle, "; ".join(notes)) if line]
    for index, line in enumerate(lines):
        figure.text(0.06, 0.965 - 0.013 * index, line, fontsize=8.5, color=_INK_SECONDARY)
    figure.tight_layout()
    figure.subplots_adjust(top=0.93)
    path.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(path, dpi=130, facecolor="white")
    plt.close(figure)
