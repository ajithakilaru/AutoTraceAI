"""Tests of the scenario builders, background traffic and feasibility checks."""

from collections.abc import Callable

import pytest
from pydantic import ValidationError

from autotrace_ai.scenarios import (
    ScenarioFeasibilityError,
    StopAndGoCycle,
    background_traffic,
    check_feasibility,
    cut_in,
    emergency_braking,
    predict_actor_motion,
    require_feasible,
    stop_and_go,
    with_background,
)
from autotrace_ai.scenarios.feasibility import MIN_LANE_CHANGE_SPEED_MPS
from autotrace_ai.schemas import (
    ControllerParameters,
    LaneChangeEvent,
    ScenarioConfig,
    SpeedChangeEvent,
    TrafficActorConfig,
    VehicleConfig,
    load_json,
    load_scenario,
)
from autotrace_ai.simulation import highway_env_backend
from autotrace_ai.simulation.controllers import ConstantAccelerationController
from autotrace_ai.simulation.highway_env_backend import HighwayEnvBackend
from autotrace_ai.simulation.observation import IdealLeadObservationProcessor
from autotrace_ai.simulation.runner import run_scenario
from tests.conftest import (
    ALL_SCENARIO_NAMES,
    REPO_ROOT,
    SCENARIO_DIR,
    TRAFFIC_SCENARIO_NAMES,
    scenario_dict,
    set_path,
)

V1_CLEAN = load_json(REPO_ROOT / "configs" / "controllers" / "v1_clean.json", ControllerParameters)

BUILDERS: dict[str, Callable[[ControllerParameters], ScenarioConfig]] = {
    "emergency_braking": emergency_braking,
    "cut_in": cut_in,
    "stop_and_go": stop_and_go,
}


def actor(actor_id: str, position_m: float, lane: int, speed_mps: float) -> TrafficActorConfig:
    return TrafficActorConfig(
        actor_id=actor_id,
        vehicle=VehicleConfig(
            initial_position_m=position_m, initial_lane_index=lane, initial_speed_mps=speed_mps
        ),
    )


# --- builders reproduce the examples ------------------------------------------------


@pytest.mark.parametrize("name", list(BUILDERS))
def test_builder_defaults_reproduce_the_example_file(name: str) -> None:
    built = BUILDERS[name](V1_CLEAN)
    example = load_scenario(SCENARIO_DIR / f"{name}.json")
    assert built == example
    assert built.scenario_hash() == example.scenario_hash()


def test_every_example_scenario_is_listed_valid_and_feasible() -> None:
    files = sorted(path.stem for path in SCENARIO_DIR.glob("*.json"))
    assert files == sorted(ALL_SCENARIO_NAMES)
    for name in files:
        assert check_feasibility(load_scenario(SCENARIO_DIR / f"{name}.json")) == ()


def test_builder_parameters_set_the_geometry() -> None:
    scenario = emergency_braking(
        V1_CLEAN, initial_gap_m=30.0, ego_speed_mps=20.0, lead_speed_mps=20.0, set_speed_mps=25.0
    )
    lead = scenario.actors[0].vehicle
    gap_m = (
        lead.initial_position_m
        - lead.length_m / 2
        - (scenario.ego.initial_position_m + scenario.ego.length_m / 2)
    )
    assert gap_m == pytest.approx(30.0)
    assert scenario.controller.desired_speed_mps == 25.0
    assert scenario.description.endswith("follows at 20 m/s.")


def test_cut_in_without_slow_down_has_only_the_lane_change() -> None:
    scenario = cut_in(V1_CLEAN, slow_down_start_s=None)
    assert [event.event_type for event in scenario.events] == ["lane_change"]


def test_stop_and_go_builds_one_stop_and_one_resume_per_cycle() -> None:
    cycles = (
        StopAndGoCycle(2.0, 6.0, 9.0),
        StopAndGoCycle(10.0, 14.0, 9.0),
        StopAndGoCycle(18.0, 22.0, 9.0),
    )
    scenario = stop_and_go(V1_CLEAN, cycles=cycles)
    assert len(scenario.events) == 6
    assert "3 times" in scenario.description


@pytest.mark.parametrize(
    "cycles",
    [
        (),
        (StopAndGoCycle(5.0, 4.0, 8.0),),
        (StopAndGoCycle(2.0, 6.0, 8.0), StopAndGoCycle(5.0, 9.0, 8.0)),
    ],
)
def test_stop_and_go_rejects_missing_or_unordered_cycles(
    cycles: tuple[StopAndGoCycle, ...],
) -> None:
    with pytest.raises(ValueError, match="cycle"):
        stop_and_go(V1_CLEAN, cycles=cycles)


def test_builder_rejects_an_invalid_scenario() -> None:
    with pytest.raises(ValidationError, match="emergency_braking needs"):
        emergency_braking(V1_CLEAN, lead_deceleration_mps2=3.0)
    with pytest.raises(ValidationError, match="overlap"):
        emergency_braking(V1_CLEAN, initial_gap_m=-6.0)


def test_builder_rejects_an_infeasible_scenario() -> None:
    with pytest.raises(ScenarioFeasibilityError, match="changes lane"):
        cut_in(V1_CLEAN, cut_in_speed_mps=0.0, final_cut_in_speed_mps=1.0)


# --- background traffic -------------------------------------------------------------


def test_background_traffic_is_deterministic_and_seeded() -> None:
    kwargs = {
        "lanes": [1, 2],
        "vehicles_per_lane": 3,
        "first_position_m": 20.0,
        "spacing_m": 40.0,
        "speed_mps": 25.0,
        "speed_spread_mps": 2.0,
    }
    first = background_traffic(seed=7, **kwargs)  # type: ignore[arg-type]
    assert first == background_traffic(seed=7, **kwargs)  # type: ignore[arg-type]
    assert first != background_traffic(seed=8, **kwargs)  # type: ignore[arg-type]
    assert all(a.background for a in first)
    for lane in (1, 2):
        speeds = {
            a.vehicle.initial_speed_mps for a in first if a.vehicle.initial_lane_index == lane
        }
        assert len(speeds) == 1  # one speed per lane: vehicles keep their spacing
        assert 23.0 <= speeds.pop() <= 27.0


@pytest.mark.parametrize(
    ("changes", "message"),
    [
        ({"vehicles_per_lane": 0}, "vehicles_per_lane"),
        ({"spacing_m": 5.0}, "spacing_m"),
        ({"speed_spread_mps": -1.0}, "at or above 0"),
        ({"speed_mps": 69.0, "speed_spread_mps": 2.0}, "at or below"),
    ],
)
def test_background_traffic_rejects_invalid_input(changes: dict[str, float], message: str) -> None:
    kwargs = {
        "lanes": [1],
        "vehicles_per_lane": 2,
        "first_position_m": 20.0,
        "spacing_m": 40.0,
        "speed_mps": 25.0,
    } | changes
    with pytest.raises(ValueError, match=message):
        background_traffic(**kwargs)  # type: ignore[arg-type]


def test_with_background_adds_and_without_background_removes() -> None:
    base = emergency_braking(V1_CLEAN, lane_count=3)
    traffic = background_traffic(
        lanes=[1, 2], vehicles_per_lane=2, first_position_m=30.0, spacing_m=50.0, speed_mps=28.0
    )
    event = SpeedChangeEvent(
        actor_id="bg_l1_0", start_time_s=3.0, target_speed_mps=24.0, acceleration_mps2=1.0
    )
    full = with_background(base, traffic, [event])
    assert len(full.actors) == 5
    assert len(full.events) == 2
    assert base.actors == emergency_braking(V1_CLEAN, lane_count=3).actors  # unchanged
    assert full.scenario_hash() != base.scenario_hash()
    assert full.without_background() == base


def test_with_background_marks_actors_as_background() -> None:
    full = with_background(emergency_braking(V1_CLEAN), [actor("other", 40.0, 1, 30.0)])
    assert {a.actor_id: a.background for a in full.actors} == {"lead": False, "other": True}


@pytest.mark.parametrize("name", TRAFFIC_SCENARIO_NAMES)
def test_traffic_examples_reduce_to_their_principal_scenario(name: str) -> None:
    full = load_scenario(SCENARIO_DIR / f"{name}.json")
    reduced = full.without_background()
    assert any(a.background for a in full.actors)
    assert not any(a.background for a in reduced.actors)
    assert reduced.scenario_type is full.scenario_type
    assert len(reduced.actors) == 1


def test_scenario_type_rule_ignores_background_actors() -> None:
    data = scenario_dict("emergency_braking")
    data = set_path(data, ("actors", 0, "background"), True)
    with pytest.raises(ValidationError, match="emergency_braking needs"):
        ScenarioConfig.model_validate(data)


def test_scenario_without_background_actors_is_returned_unchanged() -> None:
    scenario = load_scenario(SCENARIO_DIR / "cut_in.json")
    assert scenario.without_background() == scenario


# --- feasibility --------------------------------------------------------------------


def test_vehicle_starting_before_the_road_is_infeasible() -> None:
    data = set_path(scenario_dict("emergency_braking"), ("ego", "initial_position_m"), 1.0)
    problems = check_feasibility(ScenarioConfig.model_validate(data))
    assert problems == ("'ego' starts partly before the start of the road",)


def test_actor_behind_the_ego_in_its_lane_is_infeasible() -> None:
    scenario = emergency_braking(V1_CLEAN)
    data = scenario.model_dump(mode="json")
    data["actors"].append(actor("rear", 3.0, 0, 20.0).model_dump(mode="json"))
    problems = check_feasibility(ScenarioConfig.model_validate(data))
    assert "'rear' starts behind the ego in the ego lane" in problems


def test_scripted_actors_driving_into_each_other_are_infeasible() -> None:
    base = emergency_braking(V1_CLEAN, lane_count=2)
    slow, fast = actor("slow", 100.0, 1, 20.0), actor("fast", 40.0, 1, 30.0)
    with pytest.raises(ScenarioFeasibilityError, match="'fast' and 'slow' are predicted"):
        with_background(base, [slow, fast])


def test_actor_gap_margin_is_configurable() -> None:
    base = emergency_braking(V1_CLEAN, lane_count=2)
    data = base.model_dump(mode="json")
    data["actors"] += [
        actor("a", 30.0, 1, 25.0).model_dump(mode="json"),
        actor("b", 38.0, 1, 25.0).model_dump(mode="json"),  # 3 m bumper gap, constant
    ]
    scenario = ScenarioConfig.model_validate(data)
    assert check_feasibility(scenario, min_actor_gap_m=2.0) == ()
    assert len(check_feasibility(scenario, min_actor_gap_m=4.0)) == 1
    with pytest.raises(ValueError, match="min_actor_gap_m"):
        check_feasibility(scenario, min_actor_gap_m=-1.0)


def test_lane_change_of_a_stopped_actor_is_infeasible() -> None:
    base = emergency_braking(V1_CLEAN, lane_count=3)
    parked = actor("parked", 200.0, 2, 0.0)
    move = LaneChangeEvent(actor_id="parked", start_time_s=2.0, target_lane_index=1, duration_s=2.0)
    with pytest.raises(ScenarioFeasibilityError, match="'parked' changes lane at 2 s"):
        with_background(base, [parked], [move])


def test_require_feasible_returns_the_scenario_and_lists_every_problem() -> None:
    scenario = emergency_braking(V1_CLEAN)
    assert require_feasible(scenario) is scenario
    data = set_path(scenario.model_dump(mode="json"), ("ego", "initial_position_m"), 2.0)
    data["actors"].append(actor("early", 1.0, 1, 30.0).model_dump(mode="json"))
    with pytest.raises(ScenarioFeasibilityError) as info:
        require_feasible(ScenarioConfig.model_validate(data))
    assert info.value.problems == (
        "'ego' starts partly before the start of the road",
        "'early' starts partly before the start of the road",
    )


def test_lane_change_speed_threshold_matches_the_backend() -> None:
    assert MIN_LANE_CHANGE_SPEED_MPS == highway_env_backend._MIN_STEERING_SPEED_MPS


@pytest.mark.parametrize(
    ("name", "position_tolerance_m", "speed_tolerance_mps"),
    [
        ("emergency_braking", 1e-9, 1e-9),  # straight motion: the same Euler integration
        ("cut_in", 0.5, 0.1),  # heading during the lane change slows motion along the road
    ],
)
def test_predicted_actor_motion_matches_the_simulator(
    name: str, position_tolerance_m: float, speed_tolerance_mps: float
) -> None:
    scenario = load_scenario(SCENARIO_DIR / f"{name}.json")
    predictions = {a.actor_id: predict_actor_motion(scenario, a) for a in scenario.actors}
    with HighwayEnvBackend() as backend:
        outcome = run_scenario(
            scenario,
            backend,
            ConstantAccelerationController(0.0),
            IdealLeadObservationProcessor(),
            run_id="predict",
        )
    compared = [world for world in outcome.trace.samples if not world.collision]
    assert len(compared) > 80
    for world in compared:  # on impact HighwayEnv pushes crashed vehicles apart
        frame = round(world.time_s / scenario.simulation.time_step_s)
        for state in world.actors:
            predicted = predictions[state.actor_id]
            assert abs(predicted.positions_m[frame] - state.position_m) <= position_tolerance_m
            assert abs(predicted.speeds_mps[frame] - state.speed_mps) <= speed_tolerance_mps
