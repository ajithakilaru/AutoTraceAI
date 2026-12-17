"""Deterministic safety metrics, computed from true kinematics only.

Every function here is a plain calculation over a :class:`SafetySeries`: no machine
learning, no language model, no randomness. The definitions are in
``docs/safety_metrics.md``; the short form, for samples ``k = 0 .. n-1`` at times
``t_k``:

* clearance ``d_k``: bumper-to-bumper distance to the target (see
  :mod:`autotrace_ai.safety.geometry`); closing speed ``c_k = v_ego,k - v_target,k``.
* time-to-collision ``TTC_k = d_k / c_k`` if a target exists and ``c_k`` exceeds the
  minimum closing speed; ``0`` if ``d_k <= 0``; undefined otherwise (no target, a
  target that is not closing, both vehicles standing).
* time headway ``THW_k = max(d_k, 0) / v_ego,k`` if a target exists and the ego is at
  least ``headway_min_speed_mps`` fast; undefined otherwise.
* deceleration ``max(0, -a_k)``, from the actual acceleration ``a_k``.
* jerk ``j_k = (a_k - a_{k-1}) / ((t_k - t_{k-2}) / 2)`` for ``k >= 2``: ``a_k`` is the
  mean acceleration over ``(t_{k-1}, t_k]``, so consecutive means are half an interval
  each from the shared sample. ``a_0`` is a convention (0), not a measurement, so
  ``j_1`` is not computed.
* time below the critical TTC: ``sum (t_{k+1} - t_k)`` over ``k < n-1`` with a defined
  ``TTC_k < critical_ttc_s`` (the condition holds until the next sample).
* brake response time: from a braking stimulus to the first sample at which the ego's
  actual deceleration reaches ``brake_response_deceleration_mps2``.
"""

import math
from collections.abc import Sequence
from dataclasses import dataclass

from autotrace_ai.ground_truth.evaluation import MetricStatus, MetricValue, SafetyMetrics
from autotrace_ai.safety.series import SafetySeries, series_problems
from autotrace_ai.schemas.safety import SafetyEvaluationConfig, Unit


def _invalid(unit: Unit, problems: Sequence[str]) -> MetricValue:
    note = "invalid data: " + "; ".join(problems)
    return MetricValue(status=MetricStatus.INVALID, unit=unit, note=note[:300])


def _not_applicable(unit: Unit, note: str) -> MetricValue:
    return MetricValue(status=MetricStatus.NOT_APPLICABLE, unit=unit, note=note)


def _extreme(
    series: SafetySeries,
    values: Sequence[float | None],
    unit: Unit,
    *,
    largest: bool,
    with_actor: bool,
    none_note: str,
) -> MetricValue:
    """Return the first smallest (or largest) defined value, with its time and actor."""
    best: tuple[float, int] | None = None
    for k, value in enumerate(values):
        if value is None:
            continue
        better = best is None or (value > best[0] if largest else value < best[0])
        if better:
            best = (value, k)
    if best is None:
        return _not_applicable(unit, none_note)
    value, k = best
    return MetricValue(
        status=MetricStatus.VALID,
        value=value,
        unit=unit,
        time_s=series.time_s[k],
        actor_id=series.target_id[k] if with_actor else None,
    )


# Per-sample series. They assume a valid series (see series_problems).


def distance_series(series: SafetySeries) -> tuple[float | None, ...]:
    """Return the clearance to the target per sample; ``None`` without a target."""
    return series.distance_m


def time_to_collision_series(
    series: SafetySeries, config: SafetyEvaluationConfig
) -> tuple[float | None, ...]:
    """Return the time-to-collision per sample; ``None`` where it is undefined."""
    values: list[float | None] = []
    for k in range(len(series)):
        distance_m = series.distance_m[k]
        target_speed_mps = series.target_speed_mps[k]
        ego_speed_mps = series.ego_speed_mps[k]
        if distance_m is None or target_speed_mps is None or ego_speed_mps is None:
            values.append(None)
        elif distance_m <= 0.0:
            values.append(0.0)
        else:
            closing_mps = ego_speed_mps - target_speed_mps
            closing = closing_mps > config.ttc_min_closing_speed_mps
            values.append(distance_m / closing_mps if closing else None)
    return tuple(values)


def time_headway_series(
    series: SafetySeries, config: SafetyEvaluationConfig
) -> tuple[float | None, ...]:
    """Return the time headway per sample; ``None`` where it is undefined."""
    values: list[float | None] = []
    for distance_m, ego_speed_mps in zip(series.distance_m, series.ego_speed_mps, strict=True):
        if (
            distance_m is None
            or ego_speed_mps is None
            or ego_speed_mps < config.headway_min_speed_mps
        ):
            values.append(None)
        else:
            values.append(max(distance_m, 0.0) / ego_speed_mps)
    return tuple(values)


def deceleration_series(series: SafetySeries) -> tuple[float, ...]:
    """Return the actual deceleration per sample, as a magnitude; 0 while not braking."""
    return tuple(max(0.0, -(a or 0.0)) for a in series.ego_acceleration_mps2)


def jerk_series(series: SafetySeries) -> tuple[float | None, ...]:
    """Return the actual longitudinal jerk per sample; ``None`` for the first two samples."""
    values: list[float | None] = [None] * min(2, len(series))
    acceleration = series.ego_acceleration_mps2
    for k in range(2, len(series)):
        previous, current = acceleration[k - 1], acceleration[k]
        spacing_s = (series.time_s[k] - series.time_s[k - 2]) / 2
        if previous is None or current is None or spacing_s <= 0.0:
            values.append(None)
        else:
            values.append((current - previous) / spacing_s)
    return tuple(values)


@dataclass(frozen=True)
class BrakeResponse:
    """One braking stimulus and the ego's response to it.

    Attributes:
        stimulus_time_s: Sample at which the stimulus began.
        actor_id: The target that gave the stimulus.
        response_time_s: First sample at or after the stimulus at which the ego's actual
            deceleration reached the response threshold; ``None`` if the run ended first.
        end_time_s: Time of the run's last sample.
    """

    stimulus_time_s: float
    actor_id: str | None
    response_time_s: float | None
    end_time_s: float

    @property
    def censored(self) -> bool:
        """Whether the run ended before the response."""
        return self.response_time_s is None

    @property
    def duration_s(self) -> float:
        """Response time; for a censored stimulus, the lower bound up to the run's end."""
        end_s = self.end_time_s if self.response_time_s is None else self.response_time_s
        return end_s - self.stimulus_time_s


def brake_responses(
    series: SafetySeries, config: SafetyEvaluationConfig
) -> tuple[BrakeResponse, ...]:
    """Return every braking stimulus of the run and the ego's response.

    A stimulus begins at sample ``k`` when the target starts braking at least
    ``brake_stimulus_deceleration_mps2`` (it was not braking that hard at ``k-1``, or
    was another vehicle), or when a new target appears in the ego's path while the ego
    closes on it faster than ``ttc_min_closing_speed_mps``, as in a cut-in. While a
    stimulus waits for its response, further stimuli are not counted separately.
    """
    responses: list[BrakeResponse] = []
    pending: tuple[float, str | None] | None = None
    end_time_s = series.time_s[-1]
    previous_braking = False
    previous_target: str | None = None
    for k in range(len(series)):
        target = series.target_id[k]
        target_acceleration = series.target_acceleration_mps2[k]
        braking = (
            target is not None
            and target_acceleration is not None
            and target_acceleration <= -config.brake_stimulus_deceleration_mps2
        )
        same_target = target is not None and target == previous_target
        speed = series.ego_speed_mps[k]
        target_speed = series.target_speed_mps[k]
        closing = (
            speed is not None
            and target_speed is not None
            and speed - target_speed > config.ttc_min_closing_speed_mps
        )
        starts_braking = braking and not (previous_braking and same_target)
        new_closing_target = target is not None and not same_target and closing
        if pending is None and (starts_braking or new_closing_target):
            pending = (series.time_s[k], target)
        acceleration = series.ego_acceleration_mps2[k]
        if (
            pending is not None
            and acceleration is not None
            and acceleration <= -config.brake_response_deceleration_mps2
        ):
            responses.append(BrakeResponse(pending[0], pending[1], series.time_s[k], end_time_s))
            pending = None
        previous_braking, previous_target = braking, target
    if pending is not None:
        responses.append(BrakeResponse(pending[0], pending[1], None, end_time_s))
    return tuple(responses)


def critical_exposure_intervals(
    series: SafetySeries, config: SafetyEvaluationConfig
) -> tuple[tuple[float, float], ...]:
    """Return the intervals ``(t_k, t_{k+1})`` whose sample ``k`` has TTC below critical."""
    ttc = time_to_collision_series(series, config)
    intervals: list[tuple[float, float]] = []
    for k in range(len(series) - 1):
        value = ttc[k]
        if value is not None and value < config.critical_ttc_s:
            intervals.append((series.time_s[k], series.time_s[k + 1]))
    return tuple(intervals)


# Summary metrics. Each returns an invalid value if the series cannot be judged.


def collision(series: SafetySeries) -> tuple[bool, float | None, str | None]:
    """Return whether the ego collided, when, and with whom (from the last sample).

    Assumes a valid series, in which a collision can only be the last sample.
    """
    if not series.collision or not series.collision[-1]:
        return False, None, None
    return True, series.time_s[-1], series.collision_actor_id[-1]


def min_distance(series: SafetySeries) -> MetricValue:
    """Minimum bumper-to-bumper clearance to the target, in m."""
    problems = series_problems(series)
    if problems:
        return _invalid(Unit.METRE, problems)
    return _extreme(
        series,
        distance_series(series),
        Unit.METRE,
        largest=False,
        with_actor=True,
        none_note="no vehicle was ever ahead in the ego's path",
    )


def min_time_to_collision(series: SafetySeries, config: SafetyEvaluationConfig) -> MetricValue:
    """Minimum valid time-to-collision, in s."""
    problems = series_problems(series)
    if problems:
        return _invalid(Unit.SECOND, problems)
    return _extreme(
        series,
        time_to_collision_series(series, config),
        Unit.SECOND,
        largest=False,
        with_actor=True,
        none_note="the ego never closed on a vehicle in its path faster than "
        f"{config.ttc_min_closing_speed_mps:g} m/s",
    )


def min_time_headway(series: SafetySeries, config: SafetyEvaluationConfig) -> MetricValue:
    """Minimum time headway, in s."""
    problems = series_problems(series)
    if problems:
        return _invalid(Unit.SECOND, problems)
    return _extreme(
        series,
        time_headway_series(series, config),
        Unit.SECOND,
        largest=False,
        with_actor=True,
        none_note="no vehicle was ahead in the ego's path while the ego drove at least "
        f"{config.headway_min_speed_mps:g} m/s",
    )


def max_brake_response_time(series: SafetySeries, config: SafetyEvaluationConfig) -> MetricValue:
    """Longest brake response time over all stimuli, in s.

    If any stimulus was still waiting for a response when the run ended, the result is
    a lower bound.
    """
    problems = series_problems(series)
    if problems:
        return _invalid(Unit.SECOND, problems)
    responses = brake_responses(series, config)
    if not responses:
        return _not_applicable(Unit.SECOND, "no braking stimulus occurred")
    worst = max(responses, key=lambda response: (response.duration_s, -response.stimulus_time_s))
    censored = [response for response in responses if response.censored]
    note = ""
    if censored:
        note = (
            f"{len(censored)} of {len(responses)} stimuli had no response before the run "
            "ended; the true maximum is at least this value"
        )
    return MetricValue(
        status=MetricStatus.LOWER_BOUND if censored else MetricStatus.VALID,
        value=worst.duration_s,
        unit=Unit.SECOND,
        time_s=worst.stimulus_time_s,
        actor_id=worst.actor_id,
        note=note,
    )


def max_deceleration(series: SafetySeries) -> MetricValue:
    """Largest actual ego deceleration, as a magnitude, in m/s^2."""
    problems = series_problems(series)
    if problems:
        return _invalid(Unit.METRE_PER_SECOND_SQUARED, problems)
    return _extreme(
        series,
        deceleration_series(series),
        Unit.METRE_PER_SECOND_SQUARED,
        largest=True,
        with_actor=False,
        none_note="",
    )


def max_jerk(series: SafetySeries) -> MetricValue:
    """Largest magnitude of the actual longitudinal jerk, in m/s^3."""
    problems = series_problems(series)
    if not problems and len(series) < 3:
        problems = [f"jerk needs at least 3 samples, the run has {len(series)}"]
    if problems:
        return _invalid(Unit.METRE_PER_SECOND_CUBED, problems)
    magnitudes = tuple(None if j is None else abs(j) for j in jerk_series(series))
    return _extreme(
        series,
        magnitudes,
        Unit.METRE_PER_SECOND_CUBED,
        largest=True,
        with_actor=False,
        none_note="",
    )


def time_below_critical_ttc(series: SafetySeries, config: SafetyEvaluationConfig) -> MetricValue:
    """Total time with a valid time-to-collision below ``critical_ttc_s``, in s."""
    problems = series_problems(series)
    if problems:
        return _invalid(Unit.SECOND, problems)
    intervals = critical_exposure_intervals(series, config)
    return MetricValue(
        status=MetricStatus.VALID,
        value=math.fsum(end - start for start, end in intervals),
        unit=Unit.SECOND,
    )


def compute_metrics(series: SafetySeries, config: SafetyEvaluationConfig) -> SafetyMetrics:
    """Return every metric of ``series``.

    Raises:
        ValueError: If ``series`` cannot be judged; see :func:`series_problems`.
    """
    problems = series_problems(series)
    if problems:
        raise ValueError("cannot compute metrics: " + "; ".join(problems))
    collided, collision_time_s, partner = collision(series)
    return SafetyMetrics(
        collision=collided,
        collision_time_s=collision_time_s,
        collision_actor_id=partner,
        min_distance=min_distance(series),
        min_time_to_collision=min_time_to_collision(series, config),
        min_time_headway=min_time_headway(series, config),
        max_brake_response_time=max_brake_response_time(series, config),
        max_deceleration=max_deceleration(series),
        max_jerk=max_jerk(series),
        time_below_critical_ttc=time_below_critical_ttc(series, config),
    )
