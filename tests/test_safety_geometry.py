"""Tests of footprints, bumper-to-bumper clearance, path membership and target choice."""

import math

import pytest

from autotrace_ai.ground_truth import ActorState, WorldState
from autotrace_ai.safety.geometry import (
    VehicleSize,
    clearance_m,
    find_target,
    footprint,
    in_path,
    nearest_actor,
    separation_m,
)

CAR = VehicleSize(length_m=5.0, width_m=2.0)
TRUCK = VehicleSize(length_m=12.0, width_m=2.5)


def actor(
    actor_id: str, x: float, y: float = 0.0, heading: float = 0.0, speed: float = 20.0
) -> ActorState:
    return ActorState(
        actor_id=actor_id,
        position_m=x,
        lateral_position_m=y,
        lane_index=max(0, round(y / 3.5)),
        speed_mps=speed,
        acceleration_mps2=0.0,
        heading_rad=heading,
    )


def world(*actors: ActorState, ego_x: float = 100.0, ego_y: float = 0.0) -> WorldState:
    return WorldState(step_index=0, time_s=0.0, ego=actor("ego", ego_x, ego_y), actors=actors)


SIZES = {"ego": CAR, "lead": CAR, "other": CAR, "truck": TRUCK, "side": CAR, "rear": CAR}


def test_footprint_of_a_straight_vehicle_is_its_rectangle() -> None:
    box = footprint(actor("lead", 50.0, 3.5), CAR)
    assert (box.rear_m, box.front_m, box.right_m, box.left_m) == (47.5, 52.5, 2.5, 4.5)


def test_footprint_of_a_turned_vehicle_encloses_the_rotated_rectangle() -> None:
    box = footprint(actor("lead", 0.0, 0.0, heading=math.pi / 2), CAR)
    assert box.front_m == pytest.approx(1.0)  # half the width along the road
    assert box.left_m == pytest.approx(2.5)  # half the length across the road
    turned = footprint(actor("lead", 0.0, 0.0, heading=0.1), CAR)
    assert turned.front_m == pytest.approx((5.0 * math.cos(0.1) + 2.0 * math.sin(0.1)) / 2)


def test_clearance_is_bumper_to_bumper_not_centre_to_centre() -> None:
    # Centres 30 m apart; a 5 m ego and a 12 m truck: 30 - 2.5 - 6 = 21.5 m.
    ego = footprint(actor("ego", 100.0), CAR)
    truck = footprint(actor("truck", 130.0), TRUCK)
    assert clearance_m(ego, truck) == pytest.approx(21.5)


def test_clearance_is_negative_when_boxes_overlap() -> None:
    ego = footprint(actor("ego", 100.0), CAR)
    lead = footprint(actor("lead", 104.0), CAR)
    assert clearance_m(ego, lead) == pytest.approx(-1.0)


def test_adjacent_lane_vehicle_is_not_in_the_path() -> None:
    # 3.5 m lanes, 2 m wide cars: 1.5 m of lateral space between them.
    ego = footprint(actor("ego", 100.0), CAR)
    side = footprint(actor("side", 105.0, 3.5), CAR)
    assert not in_path(ego, side)
    assert not in_path(ego, side, margin_m=1.49)
    assert in_path(ego, side, margin_m=1.51)


def test_vehicle_straddling_the_lane_line_is_in_the_path() -> None:
    ego = footprint(actor("ego", 100.0), CAR)
    assert in_path(ego, footprint(actor("lead", 120.0, 1.9), CAR))
    assert not in_path(ego, footprint(actor("lead", 120.0, 2.0), CAR))  # boxes only touch


def test_heading_widens_the_lateral_footprint() -> None:
    # Centre 2.2 m to the side: clear when straight, in the path when turned by 0.12 rad.
    ego = footprint(actor("ego", 100.0), CAR)
    assert not in_path(ego, footprint(actor("lead", 120.0, 2.2), CAR))
    assert in_path(ego, footprint(actor("lead", 120.0, 2.2, heading=-0.12), CAR))


def test_target_is_the_nearest_vehicle_ahead_in_the_path() -> None:
    state = world(
        actor("lead", 160.0),
        actor("other", 130.0),
        actor("side", 110.0, 3.5),
        actor("rear", 80.0),
    )
    target = find_target(state, SIZES)
    assert target is not None
    assert target.actor.actor_id == "other"
    assert target.clearance_m == pytest.approx(25.0)


def test_target_choice_uses_clearance_not_centre_position() -> None:
    # The truck's centre (140 m) is further ahead than the car's (138 m), but its long
    # body starts nearer: rear bumpers at 134 m and 135.5 m, ego front at 102.5 m.
    state = world(actor("truck", 140.0), actor("lead", 138.0))
    target = find_target(state, SIZES)
    assert target is not None
    assert target.actor.actor_id == "truck"
    assert target.clearance_m == pytest.approx(31.5)


def test_no_target_when_the_path_ahead_is_empty() -> None:
    assert find_target(world(actor("side", 120.0, 3.5), actor("rear", 50.0)), SIZES) is None
    assert find_target(world(), SIZES) is None


def test_lateral_margin_brings_adjacent_vehicles_into_the_path() -> None:
    state = world(actor("side", 120.0, 3.5))
    assert find_target(state, SIZES, margin_m=0.0) is None
    assert find_target(state, SIZES, margin_m=2.0) is not None


def test_separation_and_collision_partner() -> None:
    ego = footprint(actor("ego", 100.0), CAR)
    assert separation_m(ego, footprint(actor("lead", 105.0), CAR)) == 0.0  # touching
    assert separation_m(ego, footprint(actor("lead", 110.0, 3.5), CAR)) == pytest.approx(
        math.hypot(5.0, 1.5)
    )
    state = world(actor("lead", 105.0), actor("side", 104.0, 3.5))
    assert nearest_actor(state, SIZES) == "lead"
    assert nearest_actor(world(), SIZES) is None
