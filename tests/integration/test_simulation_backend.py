"""Integration tests for the HighwayEnv backend: initialization, progression, termination."""

import itertools
import math
from typing import Any

import pytest

from autotrace_ai.ground_truth import WorldState
from autotrace_ai.interfaces.execution import SimulationBackend
from autotrace_ai.schemas import ControllerAction, ScenarioConfig, load_scenario
from autotrace_ai.simulation.errors import SimulationError
from autotrace_ai.simulation.highway_env_backend import HighwayEnvBackend
from tests.conftest import SCENARIO_DIR, scenario_dict, set_path

TOLERANCE = 1e-9


def scenario(name: str, *changes: tuple[tuple[str | int, ...], Any]) -> ScenarioConfig:
    data = scenario_dict(name)
    for path, value in changes:
        data = set_path(data, path, value)
    return ScenarioConfig.model_validate(data)


def run_open_loop(config: ScenarioConfig, acceleration_mps2: float, steps: int) -> list[WorldState]:
    action = ControllerAction(acceleration_mps2=acceleration_mps2)
    with HighwayEnvBackend() as backend:
        states = [backend.reset(config)]
        for _ in range(steps):
            states.append(backend.step(action))
    return states


def actor(world: WorldState, actor_id: str) -> Any:
    return next(a for a in world.actors if a.actor_id == actor_id)


# --- interface and initialization ---------------------------------------------------


def test_backend_satisfies_the_interface() -> None:
    backend: SimulationBackend = HighwayEnvBackend()
    assert isinstance(backend, SimulationBackend)
    assert backend.name == "highway-env"
    assert backend.version


@pytest.mark.parametrize("name", ["emergency_braking", "cut_in", "stop_and_go"])
def test_initial_state_matches_the_scenario(name: str) -> None:
    config = load_scenario(SCENARIO_DIR / f"{name}.json")
    with HighwayEnvBackend() as backend:
        world = backend.reset(config)
    assert world.step_index == 0
    assert world.time_s == 0.0
    assert not world.collision
    expected = {"ego": config.ego} | {a.actor_id: a.vehicle for a in config.actors}
    states = [world.ego, *world.actors]
    assert [s.actor_id for s in states] == list(expected)
    for state in states:
        vehicle = expected[state.actor_id]
        assert state.position_m == vehicle.initial_position_m
        assert state.speed_mps == vehicle.initial_speed_mps
        assert state.lane_index == vehicle.initial_lane_index
        assert state.lateral_position_m == vehicle.initial_lane_index * config.lane_width_m
        assert state.heading_rad == 0.0
        assert state.acceleration_mps2 == 0.0


def test_lane_width_is_configurable() -> None:
    config = scenario("cut_in", (("lane_width_m",), 4.2))
    with HighwayEnvBackend() as backend:
        world = backend.reset(config)
    assert actor(world, "cut_in_vehicle").lateral_position_m == pytest.approx(4.2)


def test_vehicle_speed_above_highway_env_default_limit_is_kept() -> None:
    # HighwayEnv caps vehicles at 40 m/s by default; the scenario allows up to max_speed_mps.
    config = scenario(
        "emergency_braking",
        (("ego", "initial_speed_mps"), 45.0),
        (("actors", 0, "vehicle", "initial_speed_mps"), 45.0),
        (("actors", 0, "vehicle", "initial_position_m"), 200.0),
        (("controller", "desired_speed_mps"), 45.0),
    )
    states = run_open_loop(config, 0.0, 10)
    assert states[-1].ego.speed_mps == pytest.approx(45.0, abs=TOLERANCE)


# --- timing and state progression ---------------------------------------------------


@pytest.mark.parametrize(
    ("time_step_s", "control_period_s", "duration_s"),
    [(0.05, 0.1, 20.0), (0.01, 0.1, 20.0), (0.1, 0.1, 20.0), (0.02, 0.06, 18.0)],
)
def test_constant_acceleration_matches_explicit_euler(
    time_step_s: float, control_period_s: float, duration_s: float
) -> None:
    config = scenario(
        "emergency_braking",
        (("simulation", "time_step_s"), time_step_s),
        (("simulation", "control_period_s"), control_period_s),
        (("simulation", "duration_s"), duration_s),
    )
    acceleration_mps2, steps = 1.0, 20
    frames_per_step = round(control_period_s / time_step_s)
    states = run_open_loop(config, acceleration_mps2, steps)
    for k, world in enumerate(states):
        n = k * frames_per_step  # physics steps so far
        assert world.step_index == k
        assert world.time_s == pytest.approx(k * control_period_s, abs=TOLERANCE)
        # Explicit Euler: position is advanced with the speed from before the update.
        expected_x = (
            10.0 + 30.0 * n * time_step_s + acceleration_mps2 * time_step_s**2 * n * (n - 1) / 2
        )
        assert world.ego.position_m == pytest.approx(expected_x, abs=1e-6)
        assert world.ego.speed_mps == pytest.approx(
            30.0 + acceleration_mps2 * n * time_step_s, abs=1e-9
        )
        if k > 0:
            assert world.ego.acceleration_mps2 == pytest.approx(acceleration_mps2, abs=1e-6)


def test_physics_rate_changes_the_result_even_at_the_same_control_rate() -> None:
    coarse = run_open_loop(scenario("emergency_braking"), 1.0, 20)[-1]
    fine = run_open_loop(
        scenario("emergency_braking", (("simulation", "time_step_s"), 0.01)), 1.0, 20
    )[-1]
    assert coarse.time_s == pytest.approx(fine.time_s)
    assert coarse.ego.speed_mps == pytest.approx(fine.ego.speed_mps)
    assert coarse.ego.position_m != pytest.approx(fine.ego.position_m, abs=1e-6)


def test_command_beyond_vehicle_limit_is_saturated() -> None:
    states = run_open_loop(scenario("emergency_braking"), -12.0, 1)  # ego limit is 9 m/s²
    assert states[1].ego.acceleration_mps2 == pytest.approx(-9.0, abs=1e-6)


def test_braking_vehicle_stops_and_does_not_reverse() -> None:
    states = run_open_loop(scenario("stop_and_go"), -9.0, 30)  # 10 m/s stops after ~1.1 s
    stopped = [w for w in states if w.time_s >= 1.2]
    assert all(w.ego.speed_mps == 0.0 for w in stopped)
    assert len({w.ego.position_m for w in stopped}) == 1
    assert all(b.ego.position_m >= a.ego.position_m for a, b in itertools.pairwise(states))


def test_scripted_speed_change_follows_the_event() -> None:
    states = run_open_loop(scenario("emergency_braking"), -1.0, 100)  # ego falls back, no crash
    by_time = {round(w.time_s, 6): actor(w, "lead") for w in states}
    assert by_time[5.0].speed_mps == 30.0  # event starts at 5 s
    assert by_time[6.0].speed_mps == pytest.approx(22.0, abs=1e-9)  # 30 - 8 * 1
    assert by_time[6.0].acceleration_mps2 == pytest.approx(-8.0, abs=1e-6)
    assert by_time[9.0].speed_mps == 0.0  # 30 / 8 = 3.75 s after the start
    assert by_time[9.5].position_m == by_time[9.0].position_m


def test_scripted_lane_change_moves_the_actor_into_the_ego_lane() -> None:
    states = run_open_loop(scenario("cut_in"), -2.0, 90)
    cut_in = {round(w.time_s, 6): actor(w, "cut_in_vehicle") for w in states}
    before = [cut_in[t] for t in cut_in if t <= 4.0]
    assert all(s.lateral_position_m == 3.5 and s.heading_rad == 0.0 for s in before)
    assert cut_in[5.5].lane_index in (0, 1)
    assert 0.5 < cut_in[5.5].lateral_position_m < 3.0  # mid-manoeuvre
    settled = cut_in[8.5]
    assert settled.lane_index == 0
    assert abs(settled.lateral_position_m) < 0.05
    assert abs(settled.heading_rad) < 0.01


# --- termination ------------------------------------------------------------------


def test_collision_terminates_the_run() -> None:
    action = ControllerAction(acceleration_mps2=0.0)  # ego ignores the braking lead
    with HighwayEnvBackend() as backend:
        world = backend.reset(scenario("emergency_braking"))
        previous = world
        while not backend.done:
            previous, world = world, backend.step(action)
        assert world.collision
        assert 5.0 < world.time_s < 20.0
        assert world.time_s - previous.time_s <= 0.1 + TOLERANCE  # may end mid-period
        with pytest.raises(SimulationError, match="the run has ended"):
            backend.step(action)


def test_run_completes_at_the_scenario_duration() -> None:
    config = scenario(
        "emergency_braking",
        (("events", 0, "start_time_s"), 2.0),
        (("simulation", "duration_s"), 3.0),
    )
    action = ControllerAction(acceleration_mps2=0.0)
    with HighwayEnvBackend() as backend:
        world = backend.reset(config)
        steps = 0
        while not backend.done:
            world = backend.step(action)
            steps += 1
        assert steps == 30
        assert world.time_s == pytest.approx(3.0)
        assert not world.collision
        with pytest.raises(SimulationError):
            backend.step(action)


def test_reset_starts_a_new_run_after_termination() -> None:
    config = scenario("emergency_braking")
    action = ControllerAction(acceleration_mps2=0.0)
    with HighwayEnvBackend() as backend:
        first = backend.reset(config)
        while not backend.done:
            backend.step(action)
        again = backend.reset(config)
        assert again == first
        assert not backend.done


# --- determinism ------------------------------------------------------------------


def test_identical_inputs_give_identical_states() -> None:
    config = scenario("cut_in")
    assert run_open_loop(config, 0.5, 60) == run_open_loop(config, 0.5, 60)


# --- lifecycle and failures -------------------------------------------------------


def test_step_before_reset_fails() -> None:
    with pytest.raises(SimulationError, match="call reset"):
        HighwayEnvBackend().step(ControllerAction(acceleration_mps2=0.0))


def test_close_is_idempotent_and_ends_the_run() -> None:
    backend = HighwayEnvBackend()
    backend.reset(scenario("emergency_braking"))
    backend.close()
    backend.close()
    assert backend.done
    with pytest.raises(SimulationError):
        backend.step(ControllerAction(acceleration_mps2=0.0))


def test_simulator_failure_is_raised_not_hidden(monkeypatch: pytest.MonkeyPatch) -> None:
    from autotrace_ai.simulation import highway_env_backend

    def broken_simulate(self: Any, action: Any = None) -> None:
        raise ValueError("physics exploded")

    monkeypatch.setattr(highway_env_backend._ScenarioEnv, "_simulate", broken_simulate)
    with HighwayEnvBackend() as backend:
        backend.reset(scenario("emergency_braking"))
        with pytest.raises(SimulationError, match="failed at control step 0") as info:
            backend.step(ControllerAction(acceleration_mps2=0.0))
    assert isinstance(info.value.__cause__, ValueError)


def test_non_finite_simulator_state_is_rejected(monkeypatch: pytest.MonkeyPatch) -> None:
    from autotrace_ai.simulation import highway_env_backend

    original = highway_env_backend._ScenarioEnv._simulate

    def corrupting_simulate(self: Any, action: Any = None) -> None:
        original(self, action)
        self.vehicle.position[0] = math.nan

    monkeypatch.setattr(highway_env_backend._ScenarioEnv, "_simulate", corrupting_simulate)
    with HighwayEnvBackend() as backend:
        backend.reset(scenario("emergency_braking"))
        with pytest.raises(SimulationError, match="non-finite"):
            backend.step(ControllerAction(acceleration_mps2=0.0))


def test_invalid_render_mode_is_rejected() -> None:
    with pytest.raises(ValueError, match="render_mode"):
        HighwayEnvBackend(render_mode="human")  # type: ignore[arg-type]
