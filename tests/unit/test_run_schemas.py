"""Validation tests for telemetry, results, failure signatures and ground truth."""

from datetime import UTC, datetime
from typing import Any

import pytest
from pydantic import ValidationError

from autotrace_ai.ground_truth import (
    ActorState,
    ExperimentGroundTruth,
    ExperimentSpec,
    FaultConfig,
    FaultType,
    GroundTruthTrace,
    SafetyMetricResult,
    WorldState,
)
from autotrace_ai.schemas import (
    ControllerAction,
    EgoState,
    ExperimentMetadata,
    FailureSignature,
    SimulationResult,
    TelemetrySample,
    TerminationReason,
    VehicleObservation,
    load_json,
    load_scenario,
)
from tests.conftest import FAULT_DIR, FAULT_NAMES, FAULT_VARIANT_NAMES, SCENARIO_DIR, JsonDict

HASH_A = "a" * 64
HASH_B = "b" * 64


def make_sample(step_index: int, time_s: float) -> TelemetrySample:
    return TelemetrySample(
        step_index=step_index,
        time_s=time_s,
        ego=EgoState(position_m=10.0, lane_index=0, speed_mps=30.0, acceleration_mps2=-1.0),
        observation=VehicleObservation(
            ego_speed_mps=30.0,
            lead_detected=True,
            lead_distance_m=55.0,
            lead_relative_speed_mps=-2.0,
        ),
        action=ControllerAction(acceleration_mps2=-1.0),
    )


def make_metadata(**overrides: Any) -> ExperimentMetadata:
    fields: JsonDict = {
        "run_id": "run-0001",
        "scenario_name": "emergency_braking_highway",
        "scenario_type": "emergency_braking",
        "scenario_hash": HASH_A,
        "seed": 42,
        "backend_name": "highway-env",
        "backend_version": "1.0",
        "autotrace_version": "0.1.0",
        "dependency_versions": {"numpy": "2.0.0"},
        "created_at_utc": datetime(2026, 12, 15, 12, 0, tzinfo=UTC),
    }
    return ExperimentMetadata.model_validate(fields | overrides)


def make_world(step_index: int, time_s: float) -> WorldState:
    def state(actor_id: str, position_m: float) -> ActorState:
        return ActorState(
            actor_id=actor_id,
            position_m=position_m,
            lateral_position_m=0.0,
            lane_index=0,
            speed_mps=30.0,
            acceleration_mps2=0.0,
        )

    return WorldState(
        step_index=step_index,
        time_s=time_s,
        ego=state("ego", 10.0),
        actors=(state("lead", 70.0),),
    )


# --- observation and action --------------------------------------------------------


def test_observation_without_lead_is_valid() -> None:
    observation = VehicleObservation(ego_speed_mps=20.0, lead_detected=False)
    assert observation.lead_distance_m is None


@pytest.mark.parametrize(
    "fields",
    [
        {"lead_detected": True},
        {"lead_detected": True, "lead_distance_m": 20.0},
        {"lead_detected": False, "lead_distance_m": 20.0, "lead_relative_speed_mps": 0.0},
        {"lead_detected": True, "lead_distance_m": -3.0, "lead_relative_speed_mps": 0.0},
        {"lead_detected": True, "lead_distance_m": 20.0, "lead_relative_speed_mps": 400.0},
    ],
)
def test_inconsistent_observation_is_rejected(fields: JsonDict) -> None:
    with pytest.raises(ValidationError):
        VehicleObservation.model_validate({"ego_speed_mps": 20.0} | fields)


@pytest.mark.parametrize(
    "fields",
    [
        {"acceleration_mps2": -30.0},
        {"acceleration_mps2": 9.0},
        {"acceleration_mps2": 0.0, "steering_angle_rad": 2.0},
        {"acceleration_mps2": float("nan")},
        {"acceleration_mps2": 0.0, "throttle": 0.5},
    ],
)
def test_invalid_action_is_rejected(fields: JsonDict) -> None:
    with pytest.raises(ValidationError):
        ControllerAction.model_validate(fields)


# --- simulation result -------------------------------------------------------------


def test_completed_result_is_valid() -> None:
    result = SimulationResult(
        metadata=make_metadata(),
        samples=(make_sample(0, 0.0), make_sample(1, 0.1)),
        termination_reason=TerminationReason.COMPLETED,
    )
    assert result.collision_time_s is None


def test_collision_result_is_valid() -> None:
    SimulationResult.model_validate(
        {
            "metadata": make_metadata(),
            "samples": [make_sample(0, 0.0)],
            "termination_reason": "collision",
            "collision_time_s": 0.0,
        }
    )


@pytest.mark.parametrize(
    ("samples", "reason", "collision_time_s", "message"),
    [
        ([], "completed", None, "at least 1 item"),
        ([(1, 0.0)], "completed", None, "consecutive step_index"),
        ([(0, 0.0), (2, 0.1)], "completed", None, "consecutive step_index"),
        ([(0, 0.0), (1, 0.0)], "completed", None, "increase strictly"),
        ([(0, 0.2), (1, 0.1)], "completed", None, "increase strictly"),
        ([(0, 0.0)], "collision", None, "collision_time_s must be set exactly"),
        ([(0, 0.0)], "completed", 0.0, "collision_time_s must be set exactly"),
    ],
)
def test_invalid_result_is_rejected(
    samples: list[tuple[int, float]], reason: str, collision_time_s: float | None, message: str
) -> None:
    with pytest.raises(ValidationError, match=message):
        SimulationResult.model_validate(
            {
                "metadata": make_metadata(),
                "samples": [make_sample(index, time_s) for index, time_s in samples],
                "termination_reason": reason,
                "collision_time_s": collision_time_s,
            }
        )


@pytest.mark.parametrize(
    "overrides",
    [
        {"scenario_hash": "abc"},
        {"scenario_hash": "A" * 64},
        {"run_id": "run 1"},
        {"seed": -1},
        {"created_at_utc": datetime(2026, 12, 15, 12, 0)},  # no time zone
        {"fault_type": "nominal"},  # public metadata has no place for fault data
        {"experiment_hash": HASH_B},
    ],
)
def test_invalid_metadata_is_rejected(overrides: JsonDict) -> None:
    with pytest.raises(ValidationError):
        make_metadata(**overrides)


# --- failure signature -------------------------------------------------------------


def make_signature(**overrides: Any) -> FailureSignature:
    fields: JsonDict = {
        "run_id": "run-0001",
        "scenario_hash": HASH_A,
        "scenario_type": "emergency_braking",
        "failure_mode": "collision",
        "violated_requirement_ids": ["SR-001", "SR-002"],
        "first_violation_time_s": 7.4,
        "ego_speed_at_violation_mps": 12.0,
        "peak_deceleration_mps2": 8.0,
    }
    return FailureSignature.model_validate(fields | overrides)


def test_failure_signature_is_valid() -> None:
    assert make_signature().violated_requirement_ids == ("SR-001", "SR-002")


def test_failure_signature_with_event_pattern_is_valid() -> None:
    signature = make_signature(
        affected_actor_id="lead",
        event_pattern=[
            {"time_s": 5.0, "kind": "scenario_event", "actor_id": "lead", "detail": "speed_change"},
            {"time_s": 5.9, "kind": "aeb_activated"},
            {
                "time_s": 7.4,
                "kind": "requirement_violation",
                "actor_id": "lead",
                "detail": "min_time_to_collision",
                "requirement_id": "SR-002",
            },
            {
                "time_s": 9.5,
                "kind": "requirement_violation",
                "actor_id": "lead",
                "detail": "no_collision",
                "requirement_id": "SR-001",
            },
            {"time_s": 9.5, "kind": "collision", "actor_id": "lead"},
        ],
    )
    assert [event.kind.value for event in signature.event_pattern][-1] == "collision"


def _violation(time_s: float, requirement_id: str) -> JsonDict:
    return {
        "time_s": time_s,
        "kind": "requirement_violation",
        "detail": "no_collision",
        "requirement_id": requirement_id,
    }


@pytest.mark.parametrize(
    "overrides",
    [
        {"violated_requirement_ids": []},
        {"violated_requirement_ids": ["SR-002", "SR-001"]},
        {"violated_requirement_ids": ["SR-001", "SR-001"]},
        {"failure_mode": "sensor_fault"},
        {"peak_deceleration_mps2": -8.0},
        {"first_violation_time_s": -0.1},
        {"min_distance_m": 0.4},  # true distances are not part of the public signature
        {"event_pattern": [_violation(8.0, "SR-001"), _violation(7.0, "SR-002")]},  # order
        {"event_pattern": [_violation(7.0, "SR-001")]},  # SR-002 has no violation event
        {"event_pattern": [{"time_s": 1.0, "kind": "collision", "requirement_id": "SR-001"}]},
        {"affected_actor_id": "Lead"},
    ],
)
def test_invalid_failure_signature_is_rejected(overrides: JsonDict) -> None:
    with pytest.raises(ValidationError):
        make_signature(**overrides)


# --- fault configuration -----------------------------------------------------------


@pytest.mark.parametrize("name", FAULT_NAMES)
def test_example_fault_is_valid(name: str) -> None:
    fault = load_json(FAULT_DIR / f"{name}.json", FaultConfig)
    assert fault.fault_type is FaultType(name)


def test_every_fault_file_is_listed() -> None:
    files = sorted(path.stem for path in FAULT_DIR.glob("*.json"))
    assert files == sorted(FAULT_NAMES + FAULT_VARIANT_NAMES)


@pytest.mark.parametrize("name", FAULT_VARIANT_NAMES)
def test_sample_fault_variant_is_valid_and_named_after_its_type(name: str) -> None:
    fault = load_json(FAULT_DIR / f"{name}.json", FaultConfig)
    assert name.startswith(fault.fault_type.value)
    assert fault.fault_type is not FaultType.NOMINAL


def test_negative_distance_bias_is_valid() -> None:
    FaultConfig(fault_type=FaultType.DISTANCE_OBSERVATION_BIAS, bias_m=-3.0)


@pytest.mark.parametrize(
    ("fields", "message"),
    [
        ({"fault_type": "nominal", "delay_s": 0.5}, "delay_s is not allowed for nominal"),
        ({"fault_type": "nominal", "bias_m": 1.0}, "bias_m is not allowed for nominal"),
        ({"fault_type": "nominal", "activation_time_s": 2.0}, "must be 0 for nominal"),
        ({"fault_type": "braking_response_delay"}, "delay_s is required"),
        ({"fault_type": "braking_response_delay", "delay_s": 0.0}, "greater than 0"),
        ({"fault_type": "braking_response_delay", "delay_s": 5.0}, "less than or equal to 2"),
        (
            {"fault_type": "braking_response_delay", "delay_s": 0.5, "bias_m": 1.0},
            "bias_m is not allowed",
        ),
        ({"fault_type": "distance_observation_bias"}, "bias_m is required"),
        ({"fault_type": "distance_observation_bias", "bias_m": 0.0}, "must not be zero"),
        ({"fault_type": "distance_observation_bias", "bias_m": 80.0}, "less than or equal to 20"),
        (
            {"fault_type": "distance_observation_bias", "bias_m": 2.0, "delay_s": 0.5},
            "delay_s is not allowed",
        ),
        ({"fault_type": "relative_velocity_observation_delay"}, "delay_s is required"),
        ({"fault_type": "steering_offset", "bias_m": 1.0}, "fault_type"),
        ({"fault_type": "braking_response_delay", "delay_ms": 500}, "delay_ms"),
    ],
)
def test_invalid_fault_is_rejected(fields: JsonDict, message: str) -> None:
    with pytest.raises(ValidationError, match=message):
        FaultConfig.model_validate(fields)


def test_fault_activating_after_scenario_end_is_rejected() -> None:
    scenario = load_scenario(SCENARIO_DIR / "emergency_braking.json")
    fault = FaultConfig(
        fault_type=FaultType.BRAKING_RESPONSE_DELAY, delay_s=0.5, activation_time_s=20.0
    )
    with pytest.raises(ValidationError, match="before the scenario ends"):
        ExperimentSpec(scenario=scenario, fault=fault)


def test_ground_truth_label_requires_valid_hashes() -> None:
    fault = FaultConfig(fault_type=FaultType.NOMINAL)
    ExperimentGroundTruth(
        run_id="run-0001", scenario_hash=HASH_A, experiment_hash=HASH_B, fault=fault
    )
    with pytest.raises(ValidationError):
        ExperimentGroundTruth(
            run_id="run-0001", scenario_hash=HASH_A, experiment_hash="short", fault=fault
        )


# --- true kinematics ---------------------------------------------------------------


def test_ground_truth_trace_is_valid() -> None:
    trace = GroundTruthTrace(run_id="run-0001", samples=(make_world(0, 0.0), make_world(1, 0.1)))
    assert len(trace.samples) == 2


def test_trace_with_gap_in_steps_is_rejected() -> None:
    with pytest.raises(ValidationError, match="consecutive step_index"):
        GroundTruthTrace(run_id="run-0001", samples=(make_world(0, 0.0), make_world(3, 0.1)))


def test_world_state_ego_must_be_named_ego() -> None:
    world = make_world(0, 0.0).model_dump()
    world["ego"]["actor_id"] = "lead"
    with pytest.raises(ValidationError, match="ego state must have actor_id 'ego'"):
        WorldState.model_validate(world)


def test_world_state_with_duplicate_actor_is_rejected() -> None:
    world = make_world(0, 0.0).model_dump()
    world["actors"] = [world["actors"][0], world["actors"][0]]
    with pytest.raises(ValidationError, match="unique identifiers"):
        WorldState.model_validate(world)


def test_safety_metric_result_is_valid() -> None:
    SafetyMetricResult.model_validate(
        {
            "requirement_id": "SR-003",
            "metric": "min_distance",
            "status": "violated",
            "threshold": 2.0,
            "value": 0.4,
            "unit": "m",
            "first_violation_time_s": 7.4,
            "actor_id": "lead",
        }
    )
    SafetyMetricResult.model_validate(
        {"requirement_id": "SR-001", "metric": "no_collision", "status": "satisfied"}
    )
    SafetyMetricResult.model_validate(
        {
            "requirement_id": "SR-002",
            "metric": "min_time_to_collision",
            "status": "satisfied",
            "threshold": 1.5,
            "unit": "s",
            "note": "not applicable: no closing target",
        }
    )


@pytest.mark.parametrize(
    "fields",
    [
        {"status": "violated"},
        {"status": "satisfied", "first_violation_time_s": 3.0},
        {"status": "undetermined", "first_violation_time_s": 3.0},
        {"status": "satisfied", "value": 2.5},
        {"status": "satisfied", "threshold": 2.0},
        {"satisfied": True},  # the boolean field was replaced by a three-valued status
    ],
)
def test_inconsistent_safety_metric_result_is_rejected(fields: JsonDict) -> None:
    with pytest.raises(ValidationError):
        SafetyMetricResult.model_validate(
            {"requirement_id": "SR-003", "metric": "min_distance"} | fields
        )
