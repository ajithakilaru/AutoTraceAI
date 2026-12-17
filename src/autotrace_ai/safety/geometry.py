"""Vehicle footprints, clearance, path membership and the ego's target, from true state.

Conventions (see ``docs/safety_metrics.md``):

* A vehicle's footprint is its rectangle (length along its heading, width across),
  enclosed in an axis-aligned bounding box in road coordinates. For a heading ``h`` the
  half extents are ``(L|cos h| + W|sin h|) / 2`` along the road and
  ``(L|sin h| + W|cos h|) / 2`` across it. The box contains the rectangle, so clearances
  computed from it are never larger than the true ones.
* Clearance is bumper to bumper: the front box's rear edge minus the rear box's front
  edge, along the road. It is negative when the boxes overlap along the road.
* Another vehicle is *in the ego's path* when its box overlaps the ego's box across the
  road, widened by a margin. A vehicle beside the ego in another lane is not.
* The ego's *target* is the in-path vehicle whose centre is ahead of the ego's centre
  and whose clearance is smallest; ties go to the smaller actor identifier.
"""

import math
from collections.abc import Mapping
from dataclasses import dataclass

from autotrace_ai.ground_truth.reference import ActorState, WorldState


@dataclass(frozen=True)
class VehicleSize:
    """Length and width of a vehicle, in metres."""

    length_m: float
    width_m: float


@dataclass(frozen=True)
class Footprint:
    """Axis-aligned bounding box of a vehicle's footprint, in road coordinates (m)."""

    rear_m: float
    front_m: float
    right_m: float
    left_m: float


def footprint(state: ActorState, size: VehicleSize) -> Footprint:
    """Return the bounding box of ``state``'s rectangle, rotated by its heading."""
    cos_h, sin_h = abs(math.cos(state.heading_rad)), abs(math.sin(state.heading_rad))
    half_along_m = (size.length_m * cos_h + size.width_m * sin_h) / 2
    half_across_m = (size.length_m * sin_h + size.width_m * cos_h) / 2
    return Footprint(
        rear_m=state.position_m - half_along_m,
        front_m=state.position_m + half_along_m,
        right_m=state.lateral_position_m - half_across_m,
        left_m=state.lateral_position_m + half_across_m,
    )


def in_path(ego: Footprint, other: Footprint, margin_m: float = 0.0) -> bool:
    """Return whether ``other`` overlaps ``ego`` across the road, widened by ``margin_m``.

    Boxes that only touch do not overlap.
    """
    return other.right_m < ego.left_m + margin_m and ego.right_m < other.left_m + margin_m


def clearance_m(rear: Footprint, front: Footprint) -> float:
    """Return the bumper-to-bumper clearance from ``rear`` to ``front`` along the road."""
    return front.rear_m - rear.front_m


def separation_m(a: Footprint, b: Footprint) -> float:
    """Return the shortest distance between two boxes; 0 if they touch or overlap."""
    gap_along_m = max(a.rear_m - b.front_m, b.rear_m - a.front_m, 0.0)
    gap_across_m = max(a.right_m - b.left_m, b.right_m - a.left_m, 0.0)
    return math.hypot(gap_along_m, gap_across_m)


@dataclass(frozen=True)
class Target:
    """The ego's target at one instant: the nearest vehicle ahead in its path."""

    actor: ActorState
    clearance_m: float


def find_target(
    world: WorldState, sizes: Mapping[str, VehicleSize], margin_m: float = 0.0
) -> Target | None:
    """Return the ego's target in ``world``, or ``None`` if its path ahead is empty.

    Args:
        world: True state of every vehicle.
        sizes: Size of every vehicle, by actor identifier, including ``ego``.
        margin_m: Extra lateral distance at which a vehicle still counts as in the path.

    Raises:
        KeyError: If a vehicle's size is missing.
    """
    ego_box = footprint(world.ego, sizes[world.ego.actor_id])
    candidates: list[tuple[float, str, ActorState]] = []
    for actor in world.actors:
        if actor.position_m <= world.ego.position_m:
            continue
        box = footprint(actor, sizes[actor.actor_id])
        if in_path(ego_box, box, margin_m):
            candidates.append((clearance_m(ego_box, box), actor.actor_id, actor))
    if not candidates:
        return None
    gap_m, _, actor = min(candidates, key=lambda item: (item[0], item[1]))
    return Target(actor=actor, clearance_m=gap_m)


def nearest_actor(world: WorldState, sizes: Mapping[str, VehicleSize]) -> str | None:
    """Return the actor whose footprint is nearest the ego's; ties go to the smaller id.

    Used to name the collision partner, because the simulator reports only that the ego
    collided, not with whom.
    """
    ego_box = footprint(world.ego, sizes[world.ego.actor_id])
    distances = [
        (separation_m(ego_box, footprint(actor, sizes[actor.actor_id])), actor.actor_id)
        for actor in world.actors
    ]
    return min(distances)[1] if distances else None
