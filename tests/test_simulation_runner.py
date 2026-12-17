"""Closed-loop runs, test controllers, the ideal sensor and reproducibility."""

import pytest

from autotrace_ai.control.controller import AccAebController
from autotrace_ai.ground_truth import ActorState, WorldState
from autotrace_ai.interfaces.blind import DrivingController
from autotrace_ai.interfaces.execution import ObservationProcessor
from autotrace_ai.schemas import (
    ScenarioConfig,
    TerminationReason,
    VehicleObservation,
    load_scenario,
)
from autotrace_ai.simulation.controllers import ConstantAccelerationController
from autotrace_ai.simulation.highway_env_backend import HighwayEnvBackend
from autotrace_ai.simulation.observation import IdealLeadObservationProcessor
from autotrace_ai.simulation.runner import RunOutcome, run_scenario
from tests.conftest import SCENARIO_DIR, SCENARIO_NAMES, scenario_dict, set_path


def run(config: ScenarioConfig, controller: DrivingController) -> RunOutcome:
    with HighwayEnvBackend() as backend:
        return run_scenario(
            config, backend, controller, IdealLeadObservationProcessor(), run_id="test-run"
        )


def load(name: str) -> ScenarioConfig:
    return load_scenario(SCENARIO_DIR / f"{name}.json")


# --- closed loop --------------------------------------------------------------------


@pytest.mark.parametrize("name", SCENARIO_NAMES)
def test_telemetry_and_trace_are_aligned(name: str) -> None:
    outcome = run(load(name), AccAebController())
    assert len(outcome.samples) == len(outcome.trace.samples)
    for sample, world in zip(outcome.samples, outcome.trace.samples, strict=True):
        assert sample.step_index == world.step_index
        assert sample.time_s == world.time_s
        assert sample.ego.position_m == world.ego.position_m
        assert sample.ego.speed_mps == world.ego.speed_mps
        assert sample.observation.ego_speed_mps == world.ego.speed_mps


@pytest.mark.parametrize("name", SCENARIO_NAMES)
def test_constant_speed_ego_collides(name: str) -> None:
    outcome = run(load(name), ConstantAccelerationController(0.0))
    assert outcome.termination_reason is TerminationReason.COLLISION
    assert outcome.collision_time_s == outcome.final_state.time_s
    assert outcome.final_state.collision


def test_completed_run_has_one_state_per_control_step() -> None:
    config = load("stop_and_go")
    outcome = run(config, AccAebController())
    # This records what the v1_clean controller does here; it is not a safety claim.
    assert outcome.termination_reason is TerminationReason.COMPLETED
    assert outcome.collision_time_s is None
    assert len(outcome.samples) == 351  # 35 s / 0.1 s + the initial state
    assert outcome.final_state.time_s == pytest.approx(35.0)


@pytest.mark.parametrize("name", SCENARIO_NAMES)
def test_runs_are_reproducible(name: str) -> None:
    config = load(name)
    first = run(config, AccAebController())
    second = run(config, AccAebController())
    assert first == second


def test_scripted_scenarios_do_not_depend_on_the_seed() -> None:
    # The seed reaches HighwayEnv's generator, but scripted actors draw no random numbers.
    data = scenario_dict("cut_in")
    other = ScenarioConfig.model_validate(set_path(data, ("simulation", "seed"), 7))
    assert other.scenario_hash() != load("cut_in").scenario_hash()
    assert run(other, AccAebController()).trace.samples == (
        run(load("cut_in"), AccAebController()).trace.samples
    )


# --- test controllers ---------------------------------------------------------------


def test_controllers_satisfy_the_interface() -> None:
    assert isinstance(ConstantAccelerationController(), DrivingController)
    assert isinstance(AccAebController(), DrivingController)


def observation(
    speed: float, gap: float | None = None, rel: float | None = None
) -> VehicleObservation:
    return VehicleObservation(
        ego_speed_mps=speed,
        lead_detected=gap is not None,
        lead_distance_m=gap,
        lead_relative_speed_mps=rel,
    )


def test_constant_controller_ignores_the_observation() -> None:
    controller = ConstantAccelerationController(-1.5)
    assert controller.act(observation(10.0, 2.0, -5.0)).acceleration_mps2 == -1.5
    assert controller.status() is None


def test_telemetry_records_the_controller_status() -> None:
    outcome = run(load("emergency_braking"), AccAebController())
    statuses = [sample.controller_status for sample in outcome.samples]
    assert all(status is not None for status in statuses)
    constant = run(load("emergency_braking"), ConstantAccelerationController(0.0))
    assert all(sample.controller_status is None for sample in constant.samples)


# --- ideal sensor -------------------------------------------------------------------


def state(actor_id: str, position_m: float, lane: int = 0, speed: float = 20.0) -> ActorState:
    return ActorState(
        actor_id=actor_id,
        position_m=position_m,
        lateral_position_m=lane * 3.5,
        lane_index=lane,
        speed_mps=speed,
        acceleration_mps2=0.0,
    )


def world(*actors: ActorState) -> WorldState:
    return WorldState(step_index=0, time_s=0.0, ego=state("ego", 10.0), actors=actors)


def make_processor(detection_range_m: float = 150.0) -> ObservationProcessor:
    processor = IdealLeadObservationProcessor(detection_range_m)
    processor.reset(load("cut_in"))  # 5 m vehicles; actor 'cut_in_vehicle'
    return processor


def test_sensor_reports_bumper_to_bumper_gap_and_relative_speed() -> None:
    result = make_processor().observe(world(state("cut_in_vehicle", 55.0, speed=18.0)))
    assert result.lead_detected
    assert result.lead_distance_m == pytest.approx(40.0)  # 55 - 2.5 - (10 + 2.5)
    assert result.lead_relative_speed_mps == pytest.approx(-2.0)


@pytest.mark.parametrize(
    "lead",
    [
        state("cut_in_vehicle", 55.0, lane=1),  # other lane
        state("cut_in_vehicle", 5.0),  # behind
        state("cut_in_vehicle", 300.0),  # beyond range
    ],
)
def test_sensor_ignores_vehicles_that_are_not_a_lead(lead: ActorState) -> None:
    assert not make_processor().observe(world(lead)).lead_detected


def test_sensor_reports_zero_gap_when_overlapping() -> None:
    result = make_processor().observe(world(state("cut_in_vehicle", 13.0)))
    assert result.lead_distance_m == 0.0


def test_initial_observation_in_emergency_braking() -> None:
    outcome = run(load("emergency_braking"), AccAebController())
    first = outcome.samples[0].observation
    assert first.lead_distance_m == pytest.approx(55.0)  # 70 - 2.5 - (10 + 2.5)
    assert first.lead_relative_speed_mps == 0.0
