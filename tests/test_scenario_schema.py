"""Positive and negative validation tests for the scenario configuration."""

import copy
from typing import Any

import pytest
from pydantic import ValidationError

from autotrace_ai.schemas import (
    LaneChangeEvent,
    ScenarioConfig,
    ScenarioType,
    SpeedChangeEvent,
    load_scenario,
)
from tests.conftest import SCENARIO_DIR, SCENARIO_NAMES, JsonDict, scenario_dict, set_path

# --- positive -------------------------------------------------------------------


@pytest.mark.parametrize("name", SCENARIO_NAMES)
def test_example_scenario_is_valid(name: str) -> None:
    scenario = load_scenario(SCENARIO_DIR / f"{name}.json")
    assert scenario.scenario_type is ScenarioType(name)
    assert scenario.schema_version == 1


def test_vehicle_defaults_are_applied() -> None:
    scenario = load_scenario(SCENARIO_DIR / "emergency_braking.json")
    assert scenario.ego.length_m == 5.0
    assert scenario.ego.max_deceleration_mps2 == 9.0


def test_events_are_parsed_to_their_concrete_type() -> None:
    scenario = load_scenario(SCENARIO_DIR / "cut_in.json")
    assert isinstance(scenario.events[0], LaneChangeEvent)
    assert isinstance(scenario.events[1], SpeedChangeEvent)


def test_events_are_stored_sorted_by_start_time() -> None:
    data = scenario_dict("stop_and_go")
    data["events"].reverse()
    scenario = ScenarioConfig.model_validate(data)
    assert [event.start_time_s for event in scenario.events] == [3.0, 10.0, 18.0, 25.0]


def test_scenario_is_immutable() -> None:
    scenario = load_scenario(SCENARIO_DIR / "cut_in.json")
    with pytest.raises(ValidationError):
        scenario.lane_count = 3  # type: ignore[misc]


def test_event_may_end_exactly_at_scenario_end() -> None:
    data = set_path(scenario_dict("cut_in"), ("events", 0, "start_time_s"), 17.0)
    ScenarioConfig.model_validate(data)  # 17 s + 3 s == 20 s duration


# --- negative: one field out of range or of the wrong kind ------------------------

FIELD_ERRORS: list[tuple[str, tuple[str | int, ...], Any]] = [
    # physical parameter ranges
    ("emergency_braking", ("ego", "initial_speed_mps"), -1.0),
    ("emergency_braking", ("ego", "initial_speed_mps"), 108.0),  # km/h entered as m/s
    ("emergency_braking", ("ego", "length_m"), 0.5),
    ("emergency_braking", ("ego", "max_deceleration_mps2"), 25.0),
    ("emergency_braking", ("ego", "initial_position_m"), -5.0),
    ("emergency_braking", ("lane_width_m",), 1.0),
    ("emergency_braking", ("lane_count",), 0),
    ("emergency_braking", ("controller", "parameters", "time_headway_s"), 0.1),
    ("emergency_braking", ("controller", "parameters", "max_jerk_mps3"), 0.0),
    ("emergency_braking", ("controller", "parameters", "aeb_ttc_threshold_s"), -1.0),
    ("emergency_braking", ("controller", "parameters", "name"), "V1 Clean"),
    ("emergency_braking", ("controller", "controller_type"), "adaptive_cruise"),
    ("emergency_braking", ("controller", "desired_speed_mps"), 0.0),
    ("emergency_braking", ("events", 0, "acceleration_mps2"), 0.0),
    ("emergency_braking", ("events", 0, "acceleration_mps2"), -8.0),
    ("cut_in", ("events", 0, "duration_s"), 0.2),
    # scenario duration and timing
    ("emergency_braking", ("simulation", "duration_s"), 0.0),
    ("emergency_braking", ("simulation", "duration_s"), 301.0),
    ("emergency_braking", ("simulation", "time_step_s"), 0.5),
    ("emergency_braking", ("simulation", "seed"), -1),
    ("emergency_braking", ("events", 0, "start_time_s"), -1.0),
    # non-finite numbers
    ("emergency_braking", ("ego", "initial_speed_mps"), float("nan")),
    ("emergency_braking", ("simulation", "duration_s"), float("inf")),
    # identifiers and enumerations
    ("emergency_braking", ("actors", 0, "actor_id"), "ego"),
    ("emergency_braking", ("actors", 0, "actor_id"), "Lead Vehicle"),
    ("emergency_braking", ("scenario_type",), "roundabout"),
    ("emergency_braking", ("events", 0, "event_type"), "teleport"),
    ("emergency_braking", ("schema_version",), 2),
    ("emergency_braking", ("name",), "Not A Valid Name"),
    ("emergency_braking", ("safety_requirements", 0, "requirement_id"), "REQ-1"),
    # empty collections
    ("emergency_braking", ("actors",), []),
    ("emergency_braking", ("events",), []),
    ("emergency_braking", ("safety_requirements",), []),
]


@pytest.mark.parametrize(("name", "path", "value"), FIELD_ERRORS)
def test_invalid_field_is_rejected(name: str, path: tuple[str | int, ...], value: Any) -> None:
    with pytest.raises(ValidationError):
        ScenarioConfig.model_validate(set_path(scenario_dict(name), path, value))


# --- negative: units ---------------------------------------------------------------


def test_field_in_another_unit_is_rejected() -> None:
    data = scenario_dict("emergency_braking")
    data["ego"]["initial_speed_kph"] = data["ego"].pop("initial_speed_mps") * 3.6
    with pytest.raises(ValidationError, match="initial_speed_kph"):
        ScenarioConfig.model_validate(data)


SAFETY_ERRORS: list[tuple[JsonDict, str]] = [
    ({"metric": "min_distance", "threshold": 2.0, "unit": "s"}, "must use unit 'm'"),
    ({"metric": "min_time_to_collision", "threshold": 1.5, "unit": "m"}, "must use unit 's'"),
    ({"metric": "min_distance", "threshold": 2.0, "unit": "ft"}, "unit"),
    ({"metric": "min_distance", "threshold": 2.0}, "requires both threshold and unit"),
    ({"metric": "min_distance", "unit": "m"}, "requires both threshold and unit"),
    ({"metric": "min_distance", "threshold": 0.0, "unit": "m"}, "greater than 0"),
    ({"metric": "min_distance", "threshold": 500.0, "unit": "m"}, "at most 100"),
    ({"metric": "min_time_headway", "threshold": 9.0, "unit": "s"}, "at most 5"),
    ({"metric": "no_collision", "threshold": 1.0, "unit": "m"}, "neither threshold nor unit"),
]


@pytest.mark.parametrize(("fields", "message"), SAFETY_ERRORS)
def test_invalid_safety_requirement_is_rejected(fields: JsonDict, message: str) -> None:
    requirement = {"requirement_id": "SR-009", "description": "Under test.", **fields}
    data = scenario_dict("emergency_braking")
    data["safety_requirements"].append(requirement)
    with pytest.raises(ValidationError, match=message):
        ScenarioConfig.model_validate(data)


# --- negative: rules that span several fields ---------------------------------------


def _speed_change(actor_id: str, start_time_s: float, target: float, rate: float) -> JsonDict:
    return {
        "event_type": "speed_change",
        "actor_id": actor_id,
        "start_time_s": start_time_s,
        "target_speed_mps": target,
        "acceleration_mps2": rate,
    }


def _lane_change(actor_id: str, start_time_s: float, target: int, duration_s: float) -> JsonDict:
    return {
        "event_type": "lane_change",
        "actor_id": actor_id,
        "start_time_s": start_time_s,
        "target_lane_index": target,
        "duration_s": duration_s,
    }


def _expect_error(data: JsonDict, message: str) -> None:
    with pytest.raises(ValidationError, match=message):
        ScenarioConfig.model_validate(data)


def test_initial_speed_above_vehicle_maximum_is_rejected() -> None:
    data = set_path(scenario_dict("emergency_braking"), ("ego", "max_speed_mps"), 20.0)
    _expect_error(data, "initial_speed_mps must not exceed max_speed_mps")


def test_control_period_must_be_multiple_of_time_step() -> None:
    data = set_path(scenario_dict("emergency_braking"), ("simulation", "control_period_s"), 0.07)
    _expect_error(data, "control_period_s must be a whole multiple of time_step_s")


def test_control_period_shorter_than_time_step_is_rejected() -> None:
    data = set_path(scenario_dict("emergency_braking"), ("simulation", "control_period_s"), 0.01)
    _expect_error(data, "control_period_s must be a whole multiple of time_step_s")


def test_duration_must_be_multiple_of_control_period() -> None:
    data = set_path(scenario_dict("emergency_braking"), ("simulation", "duration_s"), 20.03)
    _expect_error(data, "duration_s must be a whole multiple of control_period_s")


def test_duplicate_actor_id_is_rejected() -> None:
    data = scenario_dict("emergency_braking")
    second = copy.deepcopy(data["actors"][0])
    second["vehicle"]["initial_position_m"] = 150.0
    data["actors"].append(second)
    _expect_error(data, "actor_id values must be unique")


def test_duplicate_requirement_id_is_rejected() -> None:
    data = scenario_dict("emergency_braking")
    data["safety_requirements"].append(copy.deepcopy(data["safety_requirements"][0]))
    _expect_error(data, "requirement_id values must be unique")


def test_vehicle_in_missing_lane_is_rejected() -> None:
    data = set_path(scenario_dict("stop_and_go"), ("ego", "initial_lane_index"), 1)
    _expect_error(data, "but the road has 1 lane")


def test_vehicle_wider_than_lane_is_rejected() -> None:
    data = set_path(scenario_dict("emergency_braking"), ("lane_width_m",), 2.5)
    data["ego"]["width_m"] = 2.8
    _expect_error(data, "'ego' is wider than the lane")


def test_overlapping_vehicles_are_rejected() -> None:
    data = set_path(
        scenario_dict("emergency_braking"), ("actors", 0, "vehicle", "initial_position_m"), 13.0
    )
    _expect_error(data, "'ego' and 'lead' overlap at the start")


def test_vehicles_side_by_side_in_different_lanes_are_allowed() -> None:
    data = set_path(scenario_dict("cut_in"), ("actors", 0, "vehicle", "initial_position_m"), 10.0)
    ScenarioConfig.model_validate(data)


@pytest.mark.parametrize(
    ("field", "value", "message"),
    [
        (("desired_speed_mps",), 60.0, "desired_speed_mps exceeds the ego max_speed_mps"),
        (("parameters", "max_acceleration_mps2"), 4.0, "max_acceleration_mps2 exceeds the ego"),
        (("parameters", "aeb_deceleration_mps2"), 10.0, "aeb_deceleration_mps2 exceeds the ego"),
    ],
)
def test_controller_beyond_vehicle_limits_is_rejected(
    field: tuple[str, ...], value: float, message: str
) -> None:
    data = set_path(scenario_dict("emergency_braking"), ("controller", *field), value)
    _expect_error(data, message)


# actor references


def test_event_for_unknown_actor_is_rejected() -> None:
    data = set_path(scenario_dict("emergency_braking"), ("events", 0, "actor_id"), "ghost")
    _expect_error(data, "event references unknown actor 'ghost'")


def test_event_for_ego_is_rejected() -> None:
    data = set_path(scenario_dict("emergency_braking"), ("events", 0, "actor_id"), "ego")
    _expect_error(data, "event references unknown actor 'ego'")


# event timing


def test_event_starting_at_scenario_end_is_rejected() -> None:
    data = set_path(scenario_dict("emergency_braking"), ("events", 0, "start_time_s"), 20.0)
    _expect_error(data, "not before the scenario ends")


def test_event_starting_after_scenario_end_is_rejected() -> None:
    data = set_path(scenario_dict("emergency_braking"), ("events", 0, "start_time_s"), 45.0)
    _expect_error(data, "not before the scenario ends")


def test_two_events_of_one_kind_at_the_same_time_are_rejected() -> None:
    data = scenario_dict("emergency_braking")
    data["events"].append(_speed_change("lead", 5.0, 10.0, 8.0))
    _expect_error(data, "has two speed_change events at 5.0 s")


def test_lane_change_ending_after_scenario_is_rejected() -> None:
    data = set_path(scenario_dict("cut_in"), ("events", 0, "start_time_s"), 18.0)
    _expect_error(data, "ends after the scenario")


def test_overlapping_lane_changes_are_rejected() -> None:
    data = scenario_dict("cut_in")
    data["events"].append(_lane_change("cut_in_vehicle", 5.0, 1, 3.0))
    _expect_error(data, "lane changes for 'cut_in_vehicle' overlap in time")


# event feasibility


def test_speed_change_without_effect_is_rejected() -> None:
    data = set_path(scenario_dict("emergency_braking"), ("events", 0, "target_speed_mps"), 30.0)
    _expect_error(data, "does not change its speed")


def test_speed_change_above_actor_maximum_speed_is_rejected() -> None:
    data = set_path(scenario_dict("stop_and_go"), ("events", 3, "target_speed_mps"), 60.0)
    _expect_error(data, "target speed exceeds max_speed_mps of 'lead'")


def test_braking_harder_than_actor_limit_is_rejected() -> None:
    data = set_path(scenario_dict("emergency_braking"), ("events", 0, "acceleration_mps2"), 11.0)
    _expect_error(data, "above the vehicle limit of 9.0")


def test_accelerating_harder_than_actor_limit_is_rejected() -> None:
    data = set_path(scenario_dict("stop_and_go"), ("events", 1, "acceleration_mps2"), 5.0)
    _expect_error(data, "above the vehicle limit of 3.0")


def test_lane_change_off_the_road_is_rejected() -> None:
    data = set_path(scenario_dict("cut_in"), ("events", 0, "target_lane_index"), 2)
    _expect_error(data, "targets a lane off the road")


def test_lane_change_to_own_lane_is_rejected() -> None:
    data = set_path(scenario_dict("cut_in"), ("events", 0, "target_lane_index"), 1)
    _expect_error(data, "must go to an adjacent lane")


def test_lane_change_across_two_lanes_is_rejected() -> None:
    data = set_path(scenario_dict("cut_in"), ("lane_count",), 3)
    data["actors"][0]["vehicle"]["initial_lane_index"] = 2
    _expect_error(data, "must go to an adjacent lane")


# scenario-type rules


def test_emergency_braking_needs_hard_braking() -> None:
    data = set_path(scenario_dict("emergency_braking"), ("events", 0, "acceleration_mps2"), 2.0)
    _expect_error(data, "emergency_braking needs a vehicle ahead")


def test_emergency_braking_needs_the_braking_vehicle_ahead_in_ego_lane() -> None:
    data = set_path(
        scenario_dict("emergency_braking"), ("actors", 0, "vehicle", "initial_lane_index"), 1
    )
    _expect_error(data, "emergency_braking needs a vehicle ahead")


def test_cut_in_needs_a_lane_change_into_ego_lane() -> None:
    data = scenario_dict("cut_in")
    del data["events"][0]
    _expect_error(data, "cut_in needs an actor that changes into the ego lane")


def test_stop_and_go_needs_slowing_and_speeding_up() -> None:
    data = scenario_dict("stop_and_go")
    data["events"] = data["events"][:1]
    _expect_error(data, "stop_and_go needs a vehicle ahead")
