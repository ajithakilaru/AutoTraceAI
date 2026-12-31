"""Plotly figures. They draw recorded values and compute nothing about safety."""

import math
from collections.abc import Sequence
from typing import Any, Final

import pandas as pd
import plotly.graph_objects as go
from plotly.subplots import make_subplots

from autotrace_ai.dashboard.services import Replay, VehicleTrack
from autotrace_ai.schemas.base import EGO_ACTOR_ID
from autotrace_ai.schemas.clustering import ClusteringResult
from autotrace_ai.schemas.failure import FailureSignature, SignatureEventKind
from autotrace_ai.schemas.scenario import ScenarioConfig
from autotrace_ai.schemas.telemetry import ControllerState

BLUE, ORANGE, AQUA = "#257de0", "#f47230", "#00b894"
"""Series colours in fixed order; distinguishable with colour vision deficiencies."""
INK, MUTED, GRID, NEUTRAL = "#191919", "#5f6b7a", "#e4e8ed", "#a9b3bf"
VERDICT_COLORS: Final = {"pass": "#0aac23", "fail": "#dc3c3d", "invalid": "#fbb315"}

MAX_REPLAY_FRAMES: Final = 200

_PANELS: Final = (
    ("speed_mps", "Ego speed (m/s)"),
    ("acceleration_mps2", "Measured acceleration (m/s²)"),
    ("observed_distance_m", "Observed gap (m)"),
    ("perceived_ttc_s", "Perceived TTC (s)"),
    ("controller_state", "Controller state"),
)
_TTC_SHOWN_S: Final = 15.0


def _style(figure: go.Figure, height: int, *, legend: bool) -> go.Figure:
    figure.update_layout(
        height=height,
        margin={"l": 10, "r": 10, "t": 40 if legend else 24, "b": 10},
        paper_bgcolor="#ffffff",
        plot_bgcolor="#ffffff",
        font={"family": "Source Sans, sans-serif", "size": 13, "color": INK},
        hoverlabel={"bgcolor": "#ffffff", "font": {"color": INK}},
        showlegend=legend,
        legend={"orientation": "h", "yanchor": "bottom", "y": 1.02, "x": 0},
        bargap=0.35,
    )
    axis: dict[str, Any] = {
        "gridcolor": GRID,
        "zeroline": False,
        "linecolor": GRID,
        "tickfont": {"color": MUTED},
        "automargin": True,
    }
    figure.update_xaxes(**axis)
    figure.update_yaxes(**axis)
    return figure


def telemetry_figure(
    runs: Sequence[tuple[str, pd.DataFrame]], signature: FailureSignature | None = None
) -> go.Figure:
    """Return stacked telemetry panels with a shared time axis, for one to three runs.

    Args:
        runs: Label and telemetry table of each run, the reference first.
        signature: Failure whose violations are marked.
    """
    figure = make_subplots(
        rows=len(_PANELS),
        cols=1,
        shared_xaxes=True,
        vertical_spacing=0.045,
        subplot_titles=[title for _, title in _PANELS],
        row_heights=[1, 1, 1, 1, 0.8],
    )
    for (label, frame), color, dash in zip(
        runs, (BLUE, ORANGE, AQUA), ("solid", "dash", "dot"), strict=False
    ):
        for row, (column, title) in enumerate(_PANELS, start=1):
            figure.add_trace(
                go.Scatter(
                    x=frame["time_s"],
                    y=frame[column],
                    name=label,
                    legendgroup=label,
                    showlegend=row == 1,
                    mode="lines",
                    line={
                        "color": color,
                        "width": 2,
                        "dash": dash,
                        "shape": "hv" if column == "controller_state" else "linear",
                    },
                    connectgaps=False,
                    hovertemplate=f"{label}: %{{y}}<extra>{title}</extra>",
                ),
                row=row,
                col=1,
            )
    for event in () if signature is None else signature.event_pattern:
        if event.kind is SignatureEventKind.REQUIREMENT_VIOLATION:
            text = str(event.requirement_id)
        elif event.kind is SignatureEventKind.COLLISION:
            text = "collision"
        else:
            continue
        figure.add_vline(
            x=event.time_s,
            line={"color": VERDICT_COLORS["fail"], "width": 1, "dash": "dot"},
            annotation_text=text,
            annotation_position="top left" if text == "collision" else "bottom right",
            annotation_font={"size": 11, "color": MUTED},
            annotation_bgcolor="rgba(255, 255, 255, 0.85)",
            row=1,
            col=1,
        )
    _style(figure, 820, legend=len(runs) > 1)
    figure.update_annotations(font_size=12)
    figure.update_layout(hovermode="x unified")
    figure.update_yaxes(range=[0, _TTC_SHOWN_S], row=4, col=1)
    figure.update_yaxes(
        categoryorder="array",
        categoryarray=[state.value for state in ControllerState],
        row=5,
        col=1,
    )
    figure.update_xaxes(title_text="Simulation time (s)", row=5, col=1)
    return figure


# The road.


def _corners(track: VehicleTrack, step: int) -> tuple[list[float], list[float]]:
    """Return the outline of a vehicle, closed, in road coordinates."""
    half_length, half_width = track.length_m / 2, track.width_m / 2
    cos, sin = math.cos(track.heading_rad[step]), math.sin(track.heading_rad[step])
    xs, ys = [], []
    for along, across in ((1, 1), (1, -1), (-1, -1), (-1, 1), (1, 1)):
        dx, dy = along * half_length, across * half_width
        xs.append(track.x_m[step] + dx * cos - dy * sin)
        ys.append(track.y_m[step] + dx * sin + dy * cos)
    return xs, ys


def _road_traces(replay: Replay, step: int) -> list[go.Scatter]:
    collided = replay.collision_time_s is not None and step == len(replay.times_s) - 1
    traces = []
    for name, track in replay.tracks.items():
        ego = name == EGO_ACTOR_ID
        color = VERDICT_COLORS["fail"] if ego and collided else BLUE if ego else ORANGE
        xs, ys = _corners(track, step)
        traces.append(
            go.Scatter(
                x=xs,
                y=ys,
                mode="lines",
                fill="toself",
                fillcolor=color,
                line={"color": color, "width": 1},
                hoveron="fills",
                name=name,
                text=f"{name}: {track.speed_mps[step]:.1f} m/s, x {track.x_m[step]:.1f} m",
                hoverinfo="text",
            )
        )
    traces.append(
        go.Scatter(
            x=[t.x_m[step] for t in replay.tracks.values()],
            # The ego's label is below it, so that labels stay apart when vehicles are close.
            y=[
                t.y_m[step] + (-1 if n == EGO_ACTOR_ID else 1) * (t.width_m / 2 + 0.35)
                for n, t in replay.tracks.items()
            ],
            mode="text",
            text=[f"{n} · {t.speed_mps[step]:.1f} m/s" for n, t in replay.tracks.items()],
            textfont={"size": 12, "color": INK},
            hoverinfo="skip",
        )
    )
    return traces


def _view(replay: Replay, step: int) -> list[float]:
    ego_x = replay.tracks[EGO_ACTOR_ID].x_m[step]
    return [ego_x - 30.0, ego_x + 90.0]


def road_figure(replay: Replay) -> go.Figure:
    """Return an animated top view of the recorded motion. The view moves with the ego."""
    last = len(replay.times_s) - 1
    stride = max(1, math.ceil(last / MAX_REPLAY_FRAMES))
    steps = sorted({*range(0, last + 1, stride), last})
    figure = go.Figure(data=_road_traces(replay, 0))
    width = replay.lane_width_m
    for border in range(replay.lane_count + 1):
        edge = border in (0, replay.lane_count)
        figure.add_hline(
            y=(border - 0.5) * width,
            line={"color": MUTED, "width": 2 if edge else 1, "dash": "solid" if edge else "dash"},
            layer="below",
        )
    _style(figure, 210 + 60 * replay.lane_count, legend=False)
    figure.update_layout(plot_bgcolor="#f3f5f8")
    figure.update_xaxes(title_text="Position along the road (m)", range=_view(replay, 0))
    figure.update_yaxes(
        range=[-0.75 * width, (replay.lane_count - 0.25) * width],
        tickvals=[lane * width for lane in range(replay.lane_count)],
        ticktext=[f"lane {lane}" for lane in range(replay.lane_count)],
        showgrid=False,
    )
    if len(steps) < 2:
        return figure
    figure.frames = [
        go.Frame(
            data=_road_traces(replay, step),
            name=f"{replay.times_s[step]:.2f}",
            layout={"xaxis": {"range": _view(replay, step)}},
        )
        for step in steps
    ]
    duration_ms = 1000.0 * (replay.times_s[last] - replay.times_s[0]) / (len(steps) - 1)

    def animate(target: Any, frame_ms: float) -> list[Any]:
        return [
            target,
            {
                "frame": {"duration": frame_ms, "redraw": True},
                "transition": {"duration": 0},
                "mode": "immediate",
                "fromcurrent": True,
            },
        ]

    buttons = [
        {"label": "Play", "method": "animate", "args": animate(None, duration_ms)},
        {
            "label": "Play at half speed",
            "method": "animate",
            "args": animate(None, 2 * duration_ms),
        },
        {"label": "Pause", "method": "animate", "args": animate([None], 0)},
    ]
    slider_steps = [
        {"label": f.name, "method": "animate", "args": animate([f.name], 0)} for f in figure.frames
    ]
    figure.update_layout(
        margin={"l": 10, "r": 10, "t": 50, "b": 10},
        updatemenus=[
            {
                "type": "buttons",
                "direction": "right",
                "showactive": False,
                "x": 0,
                "y": 1.02,
                "xanchor": "left",
                "yanchor": "bottom",
                "buttons": buttons,
            }
        ],
        sliders=[
            {
                "currentvalue": {"prefix": "Simulation time: ", "suffix": " s"},
                "steps": slider_steps,
                "pad": {"t": 45},
            }
        ],
    )
    return figure


def start_figure(scenario: ScenarioConfig) -> go.Figure:
    """Return a top view of the initial positions of a scenario."""
    vehicles = {EGO_ACTOR_ID: scenario.ego} | {a.actor_id: a.vehicle for a in scenario.actors}
    start = Replay(
        times_s=(0.0,),
        tracks={
            name: VehicleTrack(
                length_m=v.length_m,
                width_m=v.width_m,
                x_m=(v.initial_position_m,),
                y_m=(v.initial_lane_index * scenario.lane_width_m,),
                heading_rad=(0.0,),
                speed_mps=(v.initial_speed_mps,),
            )
            for name, v in vehicles.items()
        },
        lane_count=scenario.lane_count,
        lane_width_m=scenario.lane_width_m,
        collision_time_s=None,
    )
    figure = road_figure(start)
    positions = [v.initial_position_m for v in vehicles.values()]
    figure.update_xaxes(range=[min(positions) - 15.0, max(positions) + 15.0])
    return figure


# Counts and comparisons.


def bar_figure(labels: Sequence[str], values: Sequence[float], unit: str) -> go.Figure:
    """Return horizontal bars, one per label, with the value next to each."""
    figure = go.Figure(
        go.Bar(
            x=list(values),
            y=[label.replace("_", " ") for label in labels],
            orientation="h",
            marker={"color": BLUE, "cornerradius": 4},
            text=[f"{v:g}" for v in values],
            textposition="outside",
            cliponaxis=False,
            hovertemplate=f"%{{y}}: %{{x:g}} {unit}<extra></extra>",
        )
    )
    _style(figure, 90 + 38 * len(labels), legend=False)
    figure.update_yaxes(autorange="reversed", showgrid=False)
    figure.update_xaxes(title_text=unit)
    return figure


def verdict_figure(counts: pd.DataFrame) -> go.Figure:
    """Return stacked bars of verdicts per scenario type.

    Args:
        counts: One row per scenario type, one column per verdict.
    """
    figure = go.Figure()
    for verdict in (v for v in VERDICT_COLORS if v in counts.columns):
        figure.add_bar(
            x=counts[verdict],
            y=[str(name).replace("_", " ") for name in counts.index],
            orientation="h",
            name=verdict.upper(),
            marker={"color": VERDICT_COLORS[verdict], "line": {"color": "#ffffff", "width": 2}},
            text=[f"{verdict.upper()} {n}" if n else "" for n in counts[verdict]],
            textposition="inside",
            insidetextfont={"color": "#ffffff" if verdict == "fail" else INK},
            insidetextanchor="middle",
            hovertemplate=f"%{{y}}: %{{x}} {verdict.upper()}<extra></extra>",
        )
    _style(figure, 120 + 42 * len(counts), legend=True)
    figure.update_layout(barmode="stack")
    figure.update_yaxes(autorange="reversed", showgrid=False)
    figure.update_xaxes(title_text="runs")
    return figure


def before_after_figure(rows: Sequence[tuple[str, int, int]]) -> go.Figure:
    """Return paired bars of the size of a scenario before and after minimization."""
    figure = go.Figure()
    for index, (name, color) in enumerate((("original", NEUTRAL), ("minimized", BLUE)), start=1):
        values = [row[index] for row in rows]
        figure.add_bar(
            x=values,
            y=[row[0] for row in rows],
            orientation="h",
            name=name,
            marker={"color": color, "cornerradius": 4},
            text=values,
            textposition="outside",
            cliponaxis=False,
            hovertemplate=f"{name}: %{{x}}<extra>%{{y}}</extra>",
        )
    _style(figure, 110 + 56 * len(rows), legend=True)
    figure.update_yaxes(autorange="reversed", showgrid=False)
    figure.update_xaxes(title_text="elements")
    return figure


def interval_figure(
    labels: Sequence[str], values: Sequence[float], intervals: Sequence[tuple[float, float]], x: str
) -> go.Figure:
    """Return points with confidence intervals, one row per method."""
    figure = go.Figure(
        go.Scatter(
            x=list(values),
            y=list(labels),
            mode="markers",
            marker={"color": BLUE, "size": 10},
            error_x={
                "type": "data",
                "symmetric": False,
                "array": [high - v for v, (_, high) in zip(values, intervals, strict=True)],
                "arrayminus": [v - low for v, (low, _) in zip(values, intervals, strict=True)],
                "color": BLUE,
                "thickness": 2,
            },
            hovertemplate="%{y}: %{x}<extra></extra>",
        )
    )
    _style(figure, 90 + 34 * len(labels), legend=False)
    figure.update_yaxes(autorange="reversed")
    figure.update_xaxes(title_text=x, rangemode="tozero")
    return figure


# Clusters.


def cluster_name(cluster_id: int) -> str:
    """Return how a cluster is called on the pages."""
    return "Noise" if cluster_id == -1 else f"Cluster {cluster_id}"


def cluster_figure(result: ClusteringResult, selected: int) -> go.Figure:
    """Return the first two principal components with one cluster highlighted.

    Highlighting one cluster keeps the figure readable with any number of them.
    """
    representatives = {p.representative_run_id for p in result.profiles if not p.noise}
    groups: dict[str, list[Any]] = {"other": [], "noise": [], "selected": [], "representative": []}
    for item in result.assignments:
        if item.cluster_id == selected:
            groups["selected"].append(item)
        else:
            groups["noise" if item.noise else "other"].append(item)
        if item.run_id in representatives:
            groups["representative"].append(item)
    styles = {
        "other": ("Other clusters", {"color": NEUTRAL, "size": 7, "opacity": 0.6}),
        "noise": ("Noise", {"color": MUTED, "size": 7, "symbol": "x-thin-open"}),
        "selected": (
            cluster_name(selected),
            {"color": BLUE, "size": 9, "line": {"color": "#ffffff", "width": 1}},
        ),
        "representative": (
            "Representative run",
            {"color": INK, "size": 14, "symbol": "star-open", "line": {"width": 2}},
        ),
    }
    figure = go.Figure()
    for key, (name, marker) in styles.items():
        items = groups[key]
        if not items:
            continue
        figure.add_scatter(
            x=[i.pca_coordinates[0] for i in items],
            y=[i.pca_coordinates[1] for i in items],
            mode="markers",
            name=name,
            marker=marker,
            text=[f"{i.run_id}<br>{cluster_name(i.cluster_id)}" for i in items],
            hovertemplate="%{text}<extra></extra>",
        )
    _style(figure, 480, legend=True)
    share = result.metadata.explained_variance_ratio
    figure.update_xaxes(title_text=f"Principal component 1 ({share[0]:.0%} of variance)")
    figure.update_yaxes(title_text=f"Principal component 2 ({share[1]:.0%} of variance)")
    return figure


def state_durations(frame: pd.DataFrame) -> pd.DataFrame:
    """Return the intervals the controller spent in each state, in order."""
    state = frame["controller_state"].fillna("not reported")
    starts = frame.index[state.ne(state.shift())].tolist()
    times = frame["time_s"]
    ends = [*starts[1:], frame.index[-1]]
    return pd.DataFrame(
        [
            {
                "State": str(state[start]).replace("_", " "),
                "From (s)": times[start],
                "To (s)": times[end],
                "Duration (s)": times[end] - times[start],
            }
            for start, end in zip(starts, ends, strict=True)
        ]
    )
