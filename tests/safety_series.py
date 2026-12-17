"""Hand-made safety series for analytic tests of the metrics."""

from collections.abc import Sequence

from autotrace_ai.safety.series import SafetySeries


def make_series(
    *,
    ego_speed: Sequence[float | None],
    ego_acc: Sequence[float | None] | None = None,
    distance: Sequence[float | None] | None = None,
    target_speed: Sequence[float | None] | None = None,
    target_acc: Sequence[float | None] | None = None,
    target: Sequence[str | None] | str | None = "lead",
    period_s: float = 0.1,
    times: Sequence[float] | None = None,
    collision_at_end: bool = False,
    partner: str | None = "lead",
) -> SafetySeries:
    """Return a series of ``len(ego_speed)`` samples.

    Without ``distance`` there is no target at all. ``target`` names the target at every
    sample, or per sample. Missing accelerations default to 0.
    """
    count = len(ego_speed)
    time_s = tuple(times) if times is not None else tuple(k * period_s for k in range(count))
    if distance is None:
        targets: tuple[str | None, ...] = (None,) * count
        distances: tuple[float | None, ...] = (None,) * count
        speeds: tuple[float | None, ...] = (None,) * count
        accelerations: tuple[float | None, ...] = (None,) * count
    else:
        targets = (
            tuple(target)
            if isinstance(target, Sequence) and not isinstance(target, str)
            else (target,) * count
        )
        present = [name is not None for name in targets]
        distances = tuple(d if p else None for d, p in zip(distance, present, strict=True))
        speeds = tuple(
            (s if p else None) for s, p in zip(target_speed or [0.0] * count, present, strict=True)
        )
        accelerations = tuple(
            (a if p else None) for a, p in zip(target_acc or [0.0] * count, present, strict=True)
        )
    collisions = tuple(collision_at_end and k == count - 1 for k in range(count))
    return SafetySeries(
        time_s=time_s,
        sampling_period_s=period_s,
        ego_speed_mps=tuple(ego_speed),
        ego_acceleration_mps2=tuple(ego_acc) if ego_acc is not None else (0.0,) * count,
        target_id=targets,
        distance_m=distances,
        target_speed_mps=speeds,
        target_acceleration_mps2=accelerations,
        collision=collisions,
        collision_actor_id=tuple(partner if flag else None for flag in collisions),
    )
