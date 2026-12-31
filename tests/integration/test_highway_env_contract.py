"""Contract with HighwayEnv: every internal the adapter relies on, checked by name.

``highway_env_backend.py`` subclasses HighwayEnv classes, overrides private methods and
reads vehicle attributes (ADR-014). HighwayEnv does not promise to keep these stable.
The version is pinned below the next minor release; before raising that pin, run this
file: a failure names the internal that changed. Then run ``tests/regression/test_golden_runs.py``,
which shows whether simulated behaviour changed. See "Upgrading HighwayEnv" in
``docs/simulation.md``.
"""

import inspect
import re
import tomllib
from collections.abc import Callable
from importlib.metadata import version
from typing import Any

import numpy as np
import pytest
from highway_env.envs.common.abstract import AbstractEnv
from highway_env.envs.common.action import ContinuousAction
from highway_env.road.lane import LineType, StraightLane
from highway_env.road.road import Road, RoadNetwork
from highway_env.vehicle.graphics import VehicleGraphics
from highway_env.vehicle.kinematics import Vehicle

from autotrace_ai.schemas import load_scenario
from autotrace_ai.simulation.highway_env_backend import _AutoTraceVehicle, _ScenarioEnv
from tests.conftest import REPO_ROOT, SCENARIO_DIR


def _parameters(function: Callable[..., Any]) -> list[str]:
    return [name for name in inspect.signature(function).parameters if name != "self"]


def _starts_with(function: Callable[..., Any], expected: list[str]) -> None:
    actual = _parameters(function)
    assert actual[: len(expected)] == expected, f"{function.__qualname__}{actual}"


def _straight_road() -> Road:
    network = RoadNetwork()
    network.add_lane(
        "start", "end", StraightLane([0.0, 0.0], [1000.0, 0.0], width=4.0, line_types=None)
    )
    return Road(network=network, np_random=np.random.RandomState(0))


# --- version pin ---------------------------------------------------------------------


def _highway_env_requirement() -> str:
    pyproject = tomllib.loads((REPO_ROOT / "pyproject.toml").read_text(encoding="utf-8"))
    dependencies: list[str] = pyproject["project"]["dependencies"]
    return next(d for d in dependencies if d.startswith("highway-env"))


def test_highway_env_is_pinned_below_the_next_minor_release() -> None:
    requirement = _highway_env_requirement()
    upper = re.search(r"<\s*(\d+)\.(\d+)", requirement)
    assert upper, f"'{requirement}' has no upper bound; see docs/simulation.md"
    installed = tuple(int(part) for part in version("highway-env").split(".")[:2])
    assert installed < (int(upper[1]), int(upper[2]))


# --- environment ---------------------------------------------------------------------


@pytest.mark.parametrize(
    ("method", "parameters"),
    [
        ("_reset", []),
        ("_simulate", ["action"]),
        ("_reward", ["action"]),
        ("_is_terminated", []),
        ("_is_truncated", []),
        ("step", ["action"]),
    ],
)
def test_overridden_environment_methods_keep_their_signature(
    method: str, parameters: list[str]
) -> None:
    assert _parameters(getattr(AbstractEnv, method)) == parameters


def test_environment_configuration_keys_exist() -> None:
    keys = AbstractEnv.default_config().keys()
    for key in (
        "observation",
        "action",
        "simulation_frequency",
        "policy_frequency",
        "offscreen_rendering",
        "real_time_rendering",
        "screen_width",
        "screen_height",
        "scaling",
    ):
        assert key in keys, key


def test_continuous_action_accepts_the_configured_options() -> None:
    parameters = _parameters(ContinuousAction.__init__)
    for name in ("acceleration_range", "steering_range", "longitudinal", "lateral", "clip"):
        assert name in parameters, name


def test_reset_provides_the_attributes_the_adapter_uses() -> None:
    env = _ScenarioEnv(load_scenario(SCENARIO_DIR / "cut_in.json"), render_mode=None)
    try:
        env.reset(seed=1)
        assert env.time == 0
        assert env.steps == 0
        assert isinstance(env.np_random, np.random.Generator)
        assert isinstance(env.action_type, ContinuousAction)
        assert env.road.vehicles[0] is env.vehicle
        assert env.config["policy_frequency"] == 10.0
    finally:
        env.close()


# --- road ----------------------------------------------------------------------------


def test_road_construction_signatures() -> None:
    _starts_with(Road.__init__, ["network", "vehicles", "road_objects", "np_random"])
    _starts_with(RoadNetwork.add_lane, ["_from", "_to", "lane"])
    _starts_with(StraightLane.__init__, ["start", "end", "width", "line_types"])
    assert {"NONE", "STRIPED", "CONTINUOUS_LINE"} <= set(LineType.__members__)


def test_road_act_and_step_drive_every_vehicle() -> None:
    _starts_with(Road.step, ["dt"])
    road = _straight_road()
    vehicle = Vehicle(road, [0.0, 0.0], heading=0.0, speed=10.0)
    road.vehicles = [vehicle]
    road.act()
    road.step(0.1)
    assert float(vehicle.position[0]) == pytest.approx(1.0)


# --- vehicle -------------------------------------------------------------------------


def test_vehicle_constructor_signature() -> None:
    _starts_with(Vehicle.__init__, ["road", "position", "heading", "speed"])


def test_vehicle_step_integrates_the_action_dictionary() -> None:
    vehicle = Vehicle(_straight_road(), [0.0, 0.0], heading=0.0, speed=10.0)
    vehicle.action = {"acceleration": 2.0, "steering": 0.0}
    vehicle.step(0.5)
    # Explicit Euler: position advances with the old speed, then speed is updated.
    assert float(vehicle.position[0]) == pytest.approx(5.0)
    assert vehicle.speed == pytest.approx(11.0)


@pytest.mark.parametrize("steering_rad", [-0.6, -0.02, 0.0, 0.3])
@pytest.mark.parametrize("speed_mps", [12.0, 44.0])  # 44 m/s exceeds the speed limit
def test_the_adapter_step_equals_the_stock_vehicle_step(
    steering_rad: float, speed_mps: float
) -> None:
    # The adapter repeats Vehicle.step with portable trigonometry. A change of the stock
    # kinematic model must show up here.
    config = load_scenario(SCENARIO_DIR / "cut_in.json").ego
    ours = _AutoTraceVehicle(_straight_road(), "ego", config, 0.0)
    stock = Vehicle(_straight_road(), ours.position.copy(), heading=0.0, speed=speed_mps)
    ours.speed = speed_mps
    stock.LENGTH, stock.MAX_SPEED = ours.LENGTH, ours.MAX_SPEED
    for index in range(20):
        for vehicle in (ours, stock):
            vehicle.action = {"acceleration": 1.5, "steering": steering_rad}
            if index == 10:
                vehicle.impact = np.array([0.1, -0.2])
            vehicle.step(0.05)
    assert ours.crashed and stock.crashed
    assert ours.position == pytest.approx(stock.position, rel=1e-12, abs=1e-12)
    assert ours.heading == pytest.approx(stock.heading, rel=1e-12, abs=1e-12)
    assert ours.speed == pytest.approx(stock.speed, rel=1e-12)


def test_vehicle_speed_limit_is_read_from_the_instance() -> None:
    vehicle = Vehicle(_straight_road(), [0.0, 0.0], heading=0.0, speed=44.0)
    vehicle.MAX_SPEED = 45.0  # the adapter sets per-vehicle limits this way
    vehicle.action = {"acceleration": 5.0, "steering": 0.0}
    vehicle.step(0.1)
    assert vehicle.speed == pytest.approx(44.5)  # above HighwayEnv's class default of 40


def test_vehicle_attributes_the_adapter_reads_or_sets() -> None:
    vehicle = Vehicle(_straight_road(), [0.0, 0.0], heading=0.0, speed=10.0)
    for name in ("position", "heading", "speed", "lane_index", "crashed", "impact", "diagonal"):
        assert hasattr(vehicle, name), name
    for name in ("LENGTH", "WIDTH", "MAX_SPEED"):
        assert isinstance(getattr(Vehicle, name), float | int), name
    assert vehicle.lane_index[2] == 0  # (from node, to node, lane id)


def test_vehicle_colour_attribute_is_used_when_drawing() -> None:
    vehicle = Vehicle(_straight_road(), [0.0, 0.0])
    vehicle.color = (1, 2, 3)
    assert VehicleGraphics.get_color(vehicle) == (1, 2, 3)
    vehicle.color = None
    vehicle.crashed = True
    assert VehicleGraphics.get_color(vehicle) == VehicleGraphics.RED
