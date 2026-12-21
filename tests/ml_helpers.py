"""Hand-built run signals for feature tests."""

from collections.abc import Sequence

import numpy as np

from autotrace_ai.ml.signals import RunSignals


def make_signals(
    n: int = 50,
    *,
    period_s: float = 0.1,
    speed: Sequence[float] | float = 20.0,
    acceleration: Sequence[float] | float = 0.0,
    command: Sequence[float] | float = 0.0,
    distance: Sequence[float | None] | float | None = 30.0,
    relative_speed: Sequence[float | None] | float | None = 0.0,
    state: Sequence[str] | str = "following",
    aeb: Sequence[bool] | bool = False,
    perceived_ttc: Sequence[float | None] | float | None = None,
    lead_acceleration: Sequence[float | None] | float | None = 0.0,
    time_s: Sequence[float] | None = None,
) -> RunSignals:
    """Return signals of ``n`` samples; scalars are repeated, ``None`` means missing."""

    def floats(value: Sequence[float | None] | float | None) -> np.ndarray:
        if value is None or isinstance(value, (int, float)):
            value = [value] * n
        return np.array([np.nan if v is None else float(v) for v in value])

    def flags(value: Sequence[bool] | bool) -> np.ndarray:
        return np.array([value] * n if isinstance(value, bool) else list(value), dtype=bool)

    gap = floats(distance)
    times = (
        np.arange(n, dtype=np.float64) * period_s
        if time_s is None
        else np.array(time_s, dtype=np.float64)
    )
    states = (state,) * n if isinstance(state, str) else tuple(state)
    return RunSignals(
        run_id="rtest0000000000000000",
        time_s=times,
        ego_speed_mps=floats(speed),
        ego_acceleration_mps2=floats(acceleration),
        lead_detected=np.isfinite(gap),
        lead_distance_m=gap,
        lead_relative_speed_mps=np.where(np.isfinite(gap), floats(relative_speed), np.nan),
        command_mps2=floats(command),
        state=states,
        aeb_active=flags(aeb),
        perceived_ttc_s=floats(perceived_ttc),
        estimated_lead_acceleration_mps2=floats(lead_acceleration),
    )
