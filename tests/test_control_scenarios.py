"""Closed-loop runs of the ACC/AEB controller in HighwayEnv, judged from ground truth.

The controller sees only the ideal sensor's observations. The checks below read the
true-state trace, independently of what the controller perceived. They record what the
v1_clean tuning does in these simulated scenarios; they are not safety claims.
"""

import itertools
from typing import Any

import pytest

from autotrace_ai.control.controller import AccAebController
from autotrace_ai.schemas import ControllerState, ScenarioConfig, TerminationReason, load_scenario
from autotrace_ai.simulation.highway_env_backend import HighwayEnvBackend
from autotrace_ai.simulation.observation import IdealLeadObservationProcessor
from autotrace_ai.simulation.plots import true_lead
from autotrace_ai.simulation.runner import RunOutcome, run_scenario
from tests.conftest import SCENARIO_DIR, SCENARIO_NAMES, scenario_dict, set_path

PERIOD_S = 0.1


def run(config: ScenarioConfig) -> RunOutcome:
    with HighwayEnvBackend() as backend:
        return run_scenario(
            config, backend, AccAebController(), IdealLeadObservationProcessor(), run_id="ctrl"
        )


def scenario(name: str, *changes: tuple[tuple[str | int, ...], Any]) -> ScenarioConfig:
    data = scenario_dict(name)
    for path, value in changes:
        data = set_path(data, path, value)
    return ScenarioConfig.model_validate(data)


def true_gaps(config: ScenarioConfig, outcome: RunOutcome) -> list[float]:
    lengths = {"ego": config.ego.length_m} | {a.actor_id: a.vehicle.length_m for a in config.actors}
    leads = [true_lead(world, lengths) for world in outcome.trace.samples]
    return [lead.gap_m for lead in leads if lead is not None]


def states(outcome: RunOutcome) -> list[ControllerState]:
    result = []
    for sample in outcome.samples:
        assert sample.controller_status is not None
        result.append(sample.controller_status.state)
    return result


def aeb_steps(outcome: RunOutcome) -> int:
    return sum(state is ControllerState.EMERGENCY_BRAKING for state in states(outcome))


# --- nominal example scenarios ------------------------------------------------------


@pytest.mark.parametrize("name", SCENARIO_NAMES)
def test_nominal_runs_have_no_collision_and_keep_two_metres(name: str) -> None:
    config = load_scenario(SCENARIO_DIR / f"{name}.json")
    outcome = run(config)
    assert outcome.termination_reason is TerminationReason.COMPLETED
    assert min(true_gaps(config, outcome)) >= 2.0


@pytest.mark.parametrize("name", SCENARIO_NAMES)
def test_commands_respect_the_limits(name: str) -> None:
    config = load_scenario(SCENARIO_DIR / f"{name}.json")
    parameters = config.controller.parameters
    outcome = run(config)
    commands = [sample.action.acceleration_mps2 for sample in outcome.samples]
    assert min(commands) >= -parameters.aeb_deceleration_mps2
    assert max(commands) <= parameters.max_acceleration_mps2
    for previous, sample in itertools.pairwise(outcome.samples):
        status = sample.controller_status
        assert status is not None
        if not status.aeb_active:  # the documented emergency exception
            step = abs(sample.action.acceleration_mps2 - previous.action.acceleration_mps2)
            assert step <= parameters.max_jerk_mps3 * PERIOD_S + 1e-9
        if status.state is not ControllerState.EMERGENCY_BRAKING:
            assert status.requested_acceleration_mps2 >= -parameters.max_deceleration_mps2


# --- free driving -------------------------------------------------------------------


def test_free_driving_reaches_the_set_speed_without_overshoot() -> None:
    config = scenario(
        "emergency_braking",
        (("ego", "initial_speed_mps"), 20.0),
        (("actors", 0, "vehicle", "initial_position_m"), 2000.0),  # far beyond the sensor
        (("events", 0, "start_time_s"), 19.0),
    )
    outcome = run(config)
    assert set(states(outcome)) == {ControllerState.FREE_DRIVING}
    speeds = [world.ego.speed_mps for world in outcome.trace.samples]
    assert speeds[-1] == pytest.approx(30.0, abs=0.05)
    assert max(speeds) <= 30.0 + 1e-6


# --- following ----------------------------------------------------------------------


def test_following_settles_at_the_desired_gap() -> None:
    config = scenario(
        "emergency_braking",
        (("actors", 0, "vehicle", "initial_speed_mps"), 25.0),
        (("events", 0, "start_time_s"), 19.9),
    )
    outcome = run(config)
    gap = true_gaps(config, outcome)[-2]  # just before the lead brakes at 19.9 s
    speed = outcome.trace.samples[-2].ego.speed_mps
    assert speed == pytest.approx(25.0, abs=0.1)
    assert gap == pytest.approx(4.0 + 1.8 * 25.0, abs=1.0)
    assert states(outcome)[-2] is ControllerState.FOLLOWING
    assert aeb_steps(outcome) == 0


def test_stop_and_go_is_handled_by_the_acc_alone() -> None:
    config = load_scenario(SCENARIO_DIR / "stop_and_go.json")
    outcome = run(config)
    assert aeb_steps(outcome) == 0
    assert set(states(outcome)) == {ControllerState.FOLLOWING}


def test_cut_in_is_handled_by_the_acc_alone() -> None:
    outcome = run(load_scenario(SCENARIO_DIR / "cut_in.json"))
    assert aeb_steps(outcome) == 0
    assert states(outcome)[0] is ControllerState.FREE_DRIVING
    assert states(outcome)[-1] is ControllerState.FOLLOWING


# --- leading vehicle deceleration and emergency braking -----------------------------


def test_hard_lead_braking_triggers_aeb_and_the_ego_stops_behind_it() -> None:
    config = load_scenario(SCENARIO_DIR / "emergency_braking.json")
    outcome = run(config)
    sequence = [state for state, _ in itertools.groupby(states(outcome))]
    assert sequence == [
        ControllerState.FOLLOWING,
        ControllerState.EMERGENCY_BRAKING,
        ControllerState.STOPPED,
    ]
    first_aeb = next(
        s for s in outcome.samples if s.controller_status and s.controller_status.aeb_active
    )
    assert 5.0 < first_aeb.time_s < 7.0  # the lead starts braking at 5.0 s
    assert outcome.final_state.ego.speed_mps == 0.0
    assert min(true_gaps(config, outcome)) >= 2.0


def test_without_aeb_the_acc_alone_collides_in_emergency_braking() -> None:
    config = scenario("emergency_braking", (("controller", "parameters", "aeb_enabled"), False))
    outcome = run(config)
    assert outcome.termination_reason is TerminationReason.COLLISION
    assert aeb_steps(outcome) == 0


def test_stationary_vehicle_ahead() -> None:
    # The lead stands still 145 m ahead until 18 s, then drives off and stops again.
    config = scenario(
        "stop_and_go",
        (("ego", "initial_speed_mps"), 25.0),
        (("controller", "desired_speed_mps"), 25.0),
        (("actors", 0, "vehicle", "initial_position_m"), 160.0),
        (("actors", 0, "vehicle", "initial_speed_mps"), 0.0),
        (
            ("events",),
            [
                {
                    "event_type": "speed_change",
                    "actor_id": "lead",
                    "start_time_s": 18.0,
                    "target_speed_mps": 10.0,
                    "acceleration_mps2": 1.5,
                },
                {
                    "event_type": "speed_change",
                    "actor_id": "lead",
                    "start_time_s": 28.0,
                    "target_speed_mps": 0.0,
                    "acceleration_mps2": 2.5,
                },
            ],
        ),
    )
    outcome = run(config)
    assert outcome.termination_reason is TerminationReason.COMPLETED
    assert min(true_gaps(config, outcome)) >= 2.0
    at_17s = next(s for s in outcome.samples if s.time_s >= 17.0)
    assert at_17s.controller_status is not None
    assert at_17s.controller_status.state is ControllerState.STOPPED
    assert at_17s.ego.speed_mps == 0.0
    # Drives off after the lead moves away.
    assert any(s.time_s > 18.0 and s.ego.speed_mps > 1.0 for s in outcome.samples)


def test_identical_runs_are_reproducible() -> None:
    config = load_scenario(SCENARIO_DIR / "emergency_braking.json")
    assert run(config) == run(config)
