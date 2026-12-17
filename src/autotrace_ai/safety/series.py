"""The true-kinematics columns the metrics are computed from, and their validity checks.

:class:`SafetySeries` is a plain container that may hold missing (``None``) or
non-finite values, so that the metric functions can be tested on hand-made, faulty
input. A table built by :mod:`autotrace_ai.telemetry.recording` never contains NaN;
missing values arise only where a column is optional.
"""

import math
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Final

from autotrace_ai.ground_truth.telemetry import TelemetryTable

TIME_TOLERANCE_S: Final = 1e-6
"""Tolerance when comparing sample intervals with the sampling period."""

MIN_SAMPLES: Final = 2
"""Fewest samples a run needs to be judged: one interval fixes the sampling."""


@dataclass(frozen=True)
class SafetySeries:
    """Aligned columns of one run, one entry per sample.

    Attributes:
        time_s: Sample times.
        sampling_period_s: Nominal interval between samples.
        ego_speed_mps: True ego speed.
        ego_acceleration_mps2: Actual ego acceleration over the preceding interval.
        target_id: The ego's target, ``None`` when its path ahead is empty.
        distance_m: Bumper-to-bumper clearance to the target.
        target_speed_mps: True target speed.
        target_acceleration_mps2: Actual target acceleration.
        collision: Whether the ego is in a collision.
        collision_actor_id: Collision partner at collision samples.
    """

    time_s: tuple[float, ...]
    sampling_period_s: float
    ego_speed_mps: tuple[float | None, ...]
    ego_acceleration_mps2: tuple[float | None, ...]
    target_id: tuple[str | None, ...]
    distance_m: tuple[float | None, ...]
    target_speed_mps: tuple[float | None, ...]
    target_acceleration_mps2: tuple[float | None, ...]
    collision: tuple[bool, ...]
    collision_actor_id: tuple[str | None, ...]

    @classmethod
    def from_table(cls, table: TelemetryTable) -> "SafetySeries":
        """Take the true-kinematics columns of ``table``."""
        rows = table.rows
        return cls(
            time_s=tuple(row.time_s for row in rows),
            sampling_period_s=table.sampling_period_s,
            ego_speed_mps=tuple(row.ego_speed_mps for row in rows),
            ego_acceleration_mps2=tuple(row.ego_acceleration_mps2 for row in rows),
            target_id=tuple(row.target_id for row in rows),
            distance_m=tuple(row.true_distance_m for row in rows),
            target_speed_mps=tuple(row.target_speed_mps for row in rows),
            target_acceleration_mps2=tuple(row.target_acceleration_mps2 for row in rows),
            collision=tuple(row.collision for row in rows),
            collision_actor_id=tuple(row.collision_actor_id for row in rows),
        )

    def __len__(self) -> int:
        return len(self.time_s)


def _finite(value: float | None) -> bool:
    return value is not None and math.isfinite(value)


def _steps(indices: Sequence[int]) -> str:
    shown = ", ".join(str(index) for index in indices[:5])
    return shown + (", ..." if len(indices) > 5 else "")


def series_problems(series: SafetySeries) -> list[str]:
    """Return every reason why ``series`` cannot be judged; empty if it can.

    Checked: equal column lengths; at least :data:`MIN_SAMPLES` samples; finite,
    strictly increasing times at the sampling period (only the last interval of a
    collision run may be shorter); finite ego speed and acceleration at every sample;
    every target value present and finite exactly when there is a target; and a
    collision, if any, only at the last sample.
    """
    columns = (
        series.ego_speed_mps,
        series.ego_acceleration_mps2,
        series.target_id,
        series.distance_m,
        series.target_speed_mps,
        series.target_acceleration_mps2,
        series.collision,
        series.collision_actor_id,
    )
    count = len(series.time_s)
    if any(len(column) != count for column in columns):
        return ["columns have different lengths"]
    if count == 0:
        return ["the run has no samples"]
    if count < MIN_SAMPLES:
        return [f"the run has {count} sample; at least {MIN_SAMPLES} are needed"]
    problems: list[str] = []
    period_s = series.sampling_period_s
    if not (math.isfinite(period_s) and period_s > 0.0):
        problems.append("the sampling period is not a positive number")
    bad_times = [k for k, t in enumerate(series.time_s) if not math.isfinite(t)]
    if bad_times:
        problems.append(f"time is not finite at steps {_steps(bad_times)}")
    elif not problems:
        for k in range(1, count):
            interval_s = series.time_s[k] - series.time_s[k - 1]
            if interval_s <= 0.0:
                problems.append(f"zero or negative time step between steps {k - 1} and {k}")
                break
            last_collision = k == count - 1 and series.collision[k]
            if abs(interval_s - period_s) > TIME_TOLERANCE_S and not (
                last_collision and interval_s < period_s
            ):
                problems.append(
                    f"irregular sampling between steps {k - 1} and {k}: {interval_s:.6g} s "
                    f"instead of {period_s:g} s"
                )
                break
    for name, column in (
        ("ego speed", series.ego_speed_mps),
        ("ego acceleration", series.ego_acceleration_mps2),
    ):
        missing = [k for k, value in enumerate(column) if not _finite(value)]
        if missing:
            problems.append(f"{name} is missing or not finite at steps {_steps(missing)}")
    target_columns = (
        series.distance_m,
        series.target_speed_mps,
        series.target_acceleration_mps2,
    )
    incomplete = [
        k
        for k in range(count)
        if series.target_id[k] is not None and not all(_finite(c[k]) for c in target_columns)
    ]
    if incomplete:
        problems.append(f"target values are missing or not finite at steps {_steps(incomplete)}")
    orphaned = [
        k
        for k in range(count)
        if series.target_id[k] is None and any(c[k] is not None for c in target_columns)
    ]
    if orphaned:
        problems.append(f"target values without a target at steps {_steps(orphaned)}")
    early = [k for k in range(count - 1) if series.collision[k]]
    if early:
        problems.append(f"collision before the last sample, at steps {_steps(early)}")
    return problems
