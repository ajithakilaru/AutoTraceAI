"""Telemetry plots: one run, or a nominal and a faulty run of the same scenario.

Evaluation uses ground truth independently of the controller: speeds and the gap come
from the true-state trace, not from what the controller perceived. The controller's
requests and state come from the public telemetry it recorded; perceived gaps and
applied commands of a faulty run come from its signal trace.

The figure is a static PNG drawn with matplotlib's Agg backend, so no display is
needed. Panels share the time axis; each has one y-scale.
"""

import math
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Final

from autotrace_ai.ground_truth.reference import WorldState
from autotrace_ai.schemas.base import EGO_ACTOR_ID
from autotrace_ai.schemas.scenario import ScenarioConfig
from autotrace_ai.schemas.telemetry import ControllerState
from autotrace_ai.simulation.runner import RunOutcome

if TYPE_CHECKING:
    from matplotlib.axes import Axes

# Validated categorical slots 1-3 (blue, orange, aqua) and recessive chart chrome.
_SERIES: Final = ("#257de0", "#f47230", "#00b894")
_INK: Final = "#191919"
_INK_SECONDARY: Final = "#666666"
_GRID: Final = "#e7e7e7"
_AXIS: Final = "#c2c2c2"
_REFERENCE: Final = "#9c9c9c"
_AEB_BAND: Final = "#efefef"

_STATE_ORDER: Final = (
    ControllerState.STOPPED,
    ControllerState.EMERGENCY_BRAKING,
    ControllerState.FOLLOWING,
    ControllerState.FREE_DRIVING,
)


@dataclass(frozen=True)
class TrueLead:
    """True lead of the ego at one instant: the nearest vehicle ahead in its lane.

    Attributes:
        gap_m: True bumper-to-bumper gap.
        speed_mps: True lead speed.
    """

    gap_m: float
    speed_mps: float


def true_lead(world: WorldState, lengths_m: dict[str, float]) -> TrueLead | None:
    """Return the true lead of the ego in ``world``, or ``None`` if its lane ahead is empty."""
    ego = world.ego
    ahead = [
        actor
        for actor in world.actors
        if actor.lane_index == ego.lane_index and actor.position_m > ego.position_m
    ]
    if not ahead:
        return None
    lead = min(ahead, key=lambda actor: actor.position_m)
    gap_m = (
        lead.position_m
        - lengths_m[lead.actor_id] / 2
        - (ego.position_m + lengths_m[EGO_ACTOR_ID] / 2)
    )
    return TrueLead(max(0.0, gap_m), lead.speed_mps)


def _spans(
    times_s: Sequence[float], flags: Sequence[bool], step_s: float
) -> list[tuple[float, float]]:
    """Return the time intervals in which ``flags`` is true."""
    spans: list[tuple[float, float]] = []
    start: float | None = None
    for time_s, flag in zip(times_s, flags, strict=True):
        if flag and start is None:
            start = time_s
        elif not flag and start is not None:
            spans.append((start, time_s))
            start = None
    if start is not None:
        spans.append((start, times_s[-1] + step_s))
    return spans


def _lengths(scenario: ScenarioConfig) -> dict[str, float]:
    return {EGO_ACTOR_ID: scenario.ego.length_m} | {
        actor.actor_id: actor.vehicle.length_m for actor in scenario.actors
    }


def _set_style() -> None:
    from matplotlib import pyplot as plt

    plt.rcParams.update(
        {
            "font.family": ["Segoe UI", "DejaVu Sans", "sans-serif"],
            "font.size": 9,
            "axes.edgecolor": _AXIS,
            "axes.labelcolor": _INK_SECONDARY,
            "xtick.color": _INK_SECONDARY,
            "ytick.color": _INK_SECONDARY,
            "text.color": _INK,
        }
    )


def _legend(ax: "Axes") -> None:
    legend = ax.legend(
        loc="best",
        frameon=True,
        facecolor="white",
        edgecolor="none",
        framealpha=0.92,
        fontsize=8,
        labelcolor=_INK_SECONDARY,
    )
    legend.set_zorder(5)


def _state_axis(ax: "Axes") -> None:
    ax.set_yticks(
        range(len(_STATE_ORDER)), [state.value.replace("_", " ") for state in _STATE_ORDER]
    )
    ax.set_ylim(-0.5, len(_STATE_ORDER) - 0.5)
    ax.set_ylabel("state")
    ax.set_xlabel("time (s)")


def _state_levels(outcome: RunOutcome) -> list[float]:
    return [
        math.nan
        if sample.controller_status is None
        else float(_STATE_ORDER.index(sample.controller_status.state))
        for sample in outcome.samples
    ]


def plot_run(scenario: ScenarioConfig, outcome: RunOutcome, path: Path, *, title: str) -> None:
    """Write a four-panel telemetry plot of ``outcome`` to ``path`` as PNG.

    Args:
        scenario: The scenario that was run.
        outcome: The run's telemetry and true-state trace.
        path: Output file; parent folders are created.
        title: Figure title.
    """
    import matplotlib  # imported here so that runs without plots do not load it

    matplotlib.use("Agg")
    from matplotlib import pyplot as plt

    lengths_m = _lengths(scenario)
    parameters = scenario.controller.parameters
    period_s = scenario.simulation.control_period_s
    times_s = [world.time_s for world in outcome.trace.samples]
    leads = [true_lead(world, lengths_m) for world in outcome.trace.samples]
    ego_speed = [world.ego.speed_mps for world in outcome.trace.samples]
    lead_speed = [math.nan if lead is None else lead.speed_mps for lead in leads]
    gap = [math.nan if lead is None else lead.gap_m for lead in leads]
    desired_gap = [
        math.nan
        if lead is None
        else parameters.standstill_distance_m + parameters.time_headway_s * v
        for lead, v in zip(leads, ego_speed, strict=True)
    ]
    statuses = [sample.controller_status for sample in outcome.samples]
    command = [sample.action.acceleration_mps2 for sample in outcome.samples]
    acc_request = [math.nan if s is None else s.acc_request_mps2 for s in statuses]
    measured = [world.ego.acceleration_mps2 for world in outcome.trace.samples]
    aeb = [s is not None and s.aeb_active for s in statuses]

    _set_style()
    figure, axes = plt.subplots(
        4, 1, figsize=(9, 9.5), sharex=True, gridspec_kw={"height_ratios": [3, 3, 3, 1.4]}
    )
    speed_ax, gap_ax, accel_ax, state_ax = axes
    for ax in axes:
        ax.set_facecolor("white")
        ax.grid(axis="y", color=_GRID, linewidth=0.8)
        ax.set_axisbelow(True)
        for side in ("top", "right"):
            ax.spines[side].set_visible(False)
        for start, end in _spans(times_s, aeb, period_s):
            ax.axvspan(start, end, color=_AEB_BAND, linewidth=0, zorder=0)
        if outcome.collision_time_s is not None:
            ax.axvline(outcome.collision_time_s, color=_INK, linewidth=1.0, linestyle=":")

    speed_ax.plot(times_s, ego_speed, color=_SERIES[0], linewidth=1.8, label="ego speed (true)")
    speed_ax.plot(times_s, lead_speed, color=_SERIES[1], linewidth=1.8, label="lead speed (true)")
    speed_ax.axhline(
        scenario.controller.desired_speed_mps,
        color=_REFERENCE,
        linewidth=1.0,
        linestyle="--",
        label="set speed",
    )
    speed_ax.set_ylabel("speed (m/s)")
    speed_ax.set_ylim(bottom=0)

    gap_ax.plot(times_s, gap, color=_SERIES[0], linewidth=1.8, label="gap to lead (true)")
    gap_ax.plot(
        times_s,
        desired_gap,
        color=_REFERENCE,
        linewidth=1.0,
        linestyle="--",
        label="desired gap d0 + h·v",
    )
    gap_ax.set_ylabel("following distance (m)")
    gap_ax.set_ylim(bottom=0)

    accel_ax.plot(times_s, acc_request, color=_SERIES[1], linewidth=1.4, label="ACC request")
    accel_ax.plot(
        times_s,
        command,
        color=_SERIES[0],
        linewidth=1.8,
        label="final command",
        drawstyle="steps-post",
    )
    accel_ax.plot(times_s, measured, color=_SERIES[2], linewidth=1.4, label="measured (true)")
    accel_ax.axhline(0.0, color=_AXIS, linewidth=0.8)
    accel_ax.set_ylabel("acceleration (m/s²)")

    if any(s is not None for s in statuses):
        state_ax.plot(
            times_s, _state_levels(outcome), color=_INK, linewidth=1.6, drawstyle="steps-post"
        )
    _state_axis(state_ax)
    state_ax.set_xlim(0.0, times_s[-1])

    for ax in (speed_ax, gap_ax, accel_ax):
        _legend(ax)

    notes = ["shaded: AEB active"] if any(aeb) else []
    if outcome.collision_time_s is not None:
        notes.append(f"dotted line: collision at {outcome.collision_time_s:.2f} s")
    subtitle = (
        f"controller {parameters.name}, set speed {scenario.controller.desired_speed_mps:g} m/s, "
        f"seed {scenario.simulation.seed}, scenario hash {scenario.scenario_hash()[:12]}"
    )
    figure.suptitle(title, x=0.06, y=0.985, ha="left", fontsize=12, color=_INK)
    figure.text(0.06, 0.95, subtitle, fontsize=8.5, color=_INK_SECONDARY)
    if notes:
        figure.text(0.06, 0.935, "; ".join(notes), fontsize=8.5, color=_INK_SECONDARY)
    figure.tight_layout()
    figure.subplots_adjust(top=0.9)
    path.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(path, dpi=130, facecolor="white")
    plt.close(figure)


def plot_pair(
    scenario: ScenarioConfig,
    nominal: RunOutcome,
    faulty: RunOutcome,
    path: Path,
    *,
    title: str,
    fault_description: str,
) -> None:
    """Write a four-panel comparison of a nominal and a faulty run to ``path`` as PNG.

    Panels: true ego speed of both runs and the true lead speed; true gap of both runs
    and the gap the faulty run's controller perceived; applied acceleration of both
    runs and the command of the faulty run's controller; controller state of both.

    Args:
        scenario: The scenario both runs used.
        nominal: The nominal run.
        faulty: The faulty run.
        path: Output file; parent folders are created.
        title: Figure title.
        fault_description: One line naming the injected fault, shown under the title.
    """
    import matplotlib

    matplotlib.use("Agg")
    from matplotlib import pyplot as plt

    lengths_m = _lengths(scenario)
    period_s = scenario.simulation.control_period_s
    runs = (("nominal", nominal, _SERIES[0]), ("fault", faulty, _SERIES[1]))

    _set_style()
    figure, axes = plt.subplots(
        4, 1, figsize=(9, 9.5), sharex=True, gridspec_kw={"height_ratios": [3, 3, 3, 1.4]}
    )
    speed_ax, gap_ax, accel_ax, state_ax = axes
    aeb = [
        s.controller_status is not None and s.controller_status.aeb_active for s in faulty.samples
    ]
    fault_times_s = [world.time_s for world in faulty.trace.samples]
    for ax in axes:
        ax.set_facecolor("white")
        ax.grid(axis="y", color=_GRID, linewidth=0.8)
        ax.set_axisbelow(True)
        for side in ("top", "right"):
            ax.spines[side].set_visible(False)
        for start, end in _spans(fault_times_s, aeb, period_s):
            ax.axvspan(start, end, color=_AEB_BAND, linewidth=0, zorder=0)
        if faulty.collision_time_s is not None:
            ax.axvline(faulty.collision_time_s, color=_INK, linewidth=1.0, linestyle=":")

    nominal_leads = [true_lead(world, lengths_m) for world in nominal.trace.samples]
    nominal_times_s = [world.time_s for world in nominal.trace.samples]
    for label, outcome, color in runs:
        times_s = [world.time_s for world in outcome.trace.samples]
        leads = [true_lead(world, lengths_m) for world in outcome.trace.samples]
        speed_ax.plot(
            times_s,
            [world.ego.speed_mps for world in outcome.trace.samples],
            color=color,
            linewidth=1.8,
            label=f"ego speed, {label} (true)",
        )
        gap_ax.plot(
            times_s,
            [math.nan if lead is None else lead.gap_m for lead in leads],
            color=color,
            linewidth=1.8,
            label=f"gap, {label} (true)",
        )
        accel_ax.plot(
            times_s,
            [signal.applied_action.acceleration_mps2 for signal in outcome.signals.samples],
            color=color,
            linewidth=1.6,
            drawstyle="steps-post",
            label=f"applied command, {label}",
        )
        state_ax.plot(
            times_s, _state_levels(outcome), color=color, linewidth=1.6, drawstyle="steps-post"
        )
    speed_ax.plot(
        nominal_times_s,
        [math.nan if lead is None else lead.speed_mps for lead in nominal_leads],
        color=_SERIES[2],
        linewidth=1.4,
        label="lead speed (true, scripted)",
    )
    speed_ax.set_ylabel("speed (m/s)")
    speed_ax.set_ylim(bottom=0)

    perceived = [
        math.nan
        if s.perceived_observation.lead_distance_m is None
        else s.perceived_observation.lead_distance_m
        for s in faulty.signals.samples
    ]
    gap_ax.plot(
        fault_times_s,
        perceived,
        color=_SERIES[1],
        linewidth=1.2,
        linestyle="--",
        label="gap, fault (perceived by controller)",
    )
    gap_ax.set_ylabel("following distance (m)")
    gap_ax.set_ylim(bottom=0)

    accel_ax.plot(
        fault_times_s,
        [s.commanded_action.acceleration_mps2 for s in faulty.signals.samples],
        color=_SERIES[1],
        linewidth=1.2,
        linestyle="--",
        drawstyle="steps-post",
        label="controller command, fault",
    )
    accel_ax.axhline(0.0, color=_AXIS, linewidth=0.8)
    accel_ax.set_ylabel("acceleration (m/s²)")

    _state_axis(state_ax)
    state_ax.set_xlim(0.0, max(nominal_times_s[-1], fault_times_s[-1]))
    for ax in (speed_ax, gap_ax, accel_ax):
        _legend(ax)

    notes = ["blue: nominal run", "orange: fault run"]
    if any(aeb):
        notes.append("shaded: AEB active in fault run")
    if faulty.collision_time_s is not None:
        notes.append(f"dotted line: collision at {faulty.collision_time_s:.2f} s")
    subtitle = (
        f"{fault_description}; seed {scenario.simulation.seed}, "
        f"scenario hash {scenario.scenario_hash()[:12]}"
    )
    figure.suptitle(title, x=0.06, y=0.985, ha="left", fontsize=12, color=_INK)
    figure.text(0.06, 0.95, subtitle, fontsize=8.5, color=_INK_SECONDARY)
    figure.text(0.06, 0.935, "; ".join(notes), fontsize=8.5, color=_INK_SECONDARY)
    figure.tight_layout()
    figure.subplots_adjust(top=0.9)
    path.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(path, dpi=130, facecolor="white")
    plt.close(figure)
