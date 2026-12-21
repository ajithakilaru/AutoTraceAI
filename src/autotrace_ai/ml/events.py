"""Event-aligned time-series windows around a scenario's key event.

Runs differ in length, and the moment that matters (the lead starts braking, the
cut-in vehicle starts moving over) falls at a different time in each sampled scenario.
To compare runs, their signals are aligned on that moment, the **anchor event**, and
cut to a fixed window on a fixed time grid.

The anchor is taken from the scenario's scripted events, which are part of the public
scenario configuration:

* the first event of a non-background actor that is either a lane change *into the
  ego's lane* (a cut-in) or a speed change that *lowers* the actor's speed (braking);
* background traffic is ignored, because the scenario type does not depend on it.

In the three scenario types this is the lead's first braking (emergency braking,
stop-and-go) and the cut-in vehicle's lane change (cut-in). Outside simulation such
scripted times exist only on a proving ground; on public roads the anchor would have to
be detected from perception instead (see ``docs/features.md``).

Windows run from ``anchor - before_s`` to ``anchor + after_s`` in steps of the control
period. A grid point takes the sample at the same time (to within a tolerance) and is
missing (NaN, ``present`` False) where the run has no sample: before the run started,
or after it ended early in a collision.
"""

from dataclasses import dataclass
from typing import Final

import numpy as np

from autotrace_ai.ml.signals import BoolArray, FloatArray, RunSignals
from autotrace_ai.schemas.scenario import LaneChangeEvent, ScenarioConfig, SpeedChangeEvent

DEFAULT_BEFORE_S: Final = 2.0
"""Window length before the anchor event."""

DEFAULT_AFTER_S: Final = 6.0
"""Window length after the anchor event."""

ALIGNMENT_TOLERANCE_S: Final = 1e-6
"""Largest time difference at which a sample counts as being on a grid point."""

WINDOW_CHANNELS: Final = (
    "ego_speed_mps",
    "ego_acceleration_mps2",
    "command_mps2",
    "lead_distance_m",
    "lead_relative_speed_mps",
    "perceived_ttc_s",
)
"""Signals that :func:`event_window` aligns."""


@dataclass(frozen=True)
class AnchorEvent:
    """The key scripted event of a scenario.

    Attributes:
        time_s: Start time of the event.
        actor_id: Actor that performs it.
        kind: ``"braking"`` or ``"cut_in"``.
    """

    time_s: float
    actor_id: str
    kind: str


def anchor_event(scenario: ScenarioConfig) -> AnchorEvent | None:
    """Return the scenario's anchor event, or ``None`` if it has none.

    Events are visited in start-time order. A speed change counts as braking when its
    target speed is below the actor's speed at that point of the script.
    """
    background = {actor.actor_id for actor in scenario.actors if actor.background}
    speed_mps = {actor.actor_id: actor.vehicle.initial_speed_mps for actor in scenario.actors}
    ego_lane = scenario.ego.initial_lane_index
    for event in scenario.events:
        actor_id = event.actor_id
        if isinstance(event, SpeedChangeEvent):
            braking = event.target_speed_mps < speed_mps[actor_id]
            speed_mps[actor_id] = event.target_speed_mps
            if braking and actor_id not in background:
                return AnchorEvent(event.start_time_s, actor_id, "braking")
        elif (
            isinstance(event, LaneChangeEvent)
            and event.target_lane_index == ego_lane
            and actor_id not in background
        ):
            return AnchorEvent(event.start_time_s, actor_id, "cut_in")
    return None


@dataclass(frozen=True)
class EventWindow:
    """Signals of one run on a fixed grid relative to its anchor event.

    Attributes:
        run_id: Run identifier.
        offset_s: Grid times relative to the anchor; the same for every run.
        present: Whether the run has a sample at each grid point.
        channels: Aligned signals, NaN where absent or missing in the run.
        anchor_time_s: Absolute time of the anchor in the run.
        ended_in_window: Whether the run's last sample lies inside the window.
    """

    run_id: str
    offset_s: FloatArray
    present: BoolArray
    channels: dict[str, FloatArray]
    anchor_time_s: float
    ended_in_window: bool

    @property
    def coverage(self) -> float:
        """Fraction of grid points the run covers."""
        return float(np.mean(self.present))


def window_grid(period_s: float, before_s: float, after_s: float) -> FloatArray:
    """Return the relative grid times from ``-before_s`` to ``after_s`` inclusive.

    Raises:
        ValueError: If a length is negative or the period is not positive.
    """
    if not (period_s > 0.0 and before_s >= 0.0 and after_s >= 0.0):
        raise ValueError("the period must be positive and the window lengths non-negative")
    first = -round(before_s / period_s)
    last = round(after_s / period_s)
    return np.arange(first, last + 1, dtype=float) * period_s


def event_window(
    signals: RunSignals,
    anchor_time_s: float,
    period_s: float,
    *,
    before_s: float = DEFAULT_BEFORE_S,
    after_s: float = DEFAULT_AFTER_S,
) -> EventWindow:
    """Cut the run's signals to the window around ``anchor_time_s``.

    Args:
        signals: The run's signals.
        anchor_time_s: Absolute time of the anchor event.
        period_s: Grid spacing, normally the control period of the scenario.
        before_s: Window length before the anchor.
        after_s: Window length after the anchor.
    """
    offset_s = window_grid(period_s, before_s, after_s)
    wanted = anchor_time_s + offset_s
    index = np.searchsorted(signals.time_s, wanted - ALIGNMENT_TOLERANCE_S)
    inside = index < len(signals)
    clipped = np.minimum(index, len(signals) - 1)
    present = inside & (np.abs(signals.time_s[clipped] - wanted) <= ALIGNMENT_TOLERANCE_S)
    channels: dict[str, FloatArray] = {}
    for name in WINDOW_CHANNELS:
        values: FloatArray = getattr(signals, name)
        channels[name] = np.where(present, values[clipped], np.nan)
    end_s = signals.duration_s
    ended = bool(anchor_time_s - before_s <= end_s < anchor_time_s + after_s)
    return EventWindow(
        run_id=signals.run_id,
        offset_s=offset_s,
        present=present,
        channels=channels,
        anchor_time_s=anchor_time_s,
        ended_in_window=ended,
    )
