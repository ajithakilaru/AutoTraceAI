"""HighwayEnv adapter: an implementation of the ``SimulationBackend`` interface.

The adapter builds a straight multi-lane road and the vehicles of a
:class:`~autotrace_ai.schemas.ScenarioConfig` inside a HighwayEnv environment, steps it,
and reports the true state of every vehicle as a
:class:`~autotrace_ai.ground_truth.WorldState`. No HighwayEnv type leaves this module.

Timing. Two rates are involved and they are deliberately different:

* **Physics** runs at ``1 / time_step_s`` (HighwayEnv's ``simulation_frequency``).
  Every vehicle's kinematic bicycle model is integrated with explicit Euler steps
  of ``time_step_s``, and collisions are checked after every physics step. Scripted
  traffic actors compute their commands at this rate too.
* **Control** runs at ``1 / control_period_s`` (HighwayEnv's ``policy_frequency``).
  :meth:`HighwayEnvBackend.step` applies one ego command and advances
  ``control_period_s / time_step_s`` physics steps, holding the command constant
  (zero-order hold).

Frames and units. HighwayEnv already works in metres, seconds and radians. The road
starts at x = 0 and runs along +x. Lane ``i`` has its centre at y = ``i * lane_width_m``,
so lane 0 is the rightmost lane and +y points left, as in the schemas. Rendered images
draw +y downwards, so lane 0 appears at the top of the picture.

Changes to HighwayEnv's default behaviour, all made in this module:

* A vehicle's speed is floored at zero. HighwayEnv's kinematic model would otherwise
  integrate a braking vehicle into reverse.
* Each vehicle gets the length, width and maximum speed from its ``VehicleConfig``.
* Traffic actors are scripted from the scenario events instead of following IDM/MOBIL.
* A control step ends early at the physics step in which the ego collides.
* ``step`` computes no HighwayEnv observation and no reward; neither is used.
"""

import math
import os
from collections.abc import Sequence
from importlib.metadata import version
from typing import Any, Final, Literal

import numpy as np
from highway_env.envs.common.abstract import AbstractEnv
from highway_env.road.lane import LineType, StraightLane
from highway_env.road.road import Road, RoadNetwork
from highway_env.vehicle.kinematics import Vehicle
from numpy.typing import NDArray
from pydantic import ValidationError

from autotrace_ai.ground_truth.reference import ActorState, WorldState
from autotrace_ai.schemas.base import EGO_ACTOR_ID
from autotrace_ai.schemas.scenario import (
    AnyScenarioEvent,
    LaneChangeEvent,
    ScenarioConfig,
    SpeedChangeEvent,
    VehicleConfig,
)
from autotrace_ai.schemas.telemetry import ControllerAction
from autotrace_ai.simulation import portable_math
from autotrace_ai.simulation.errors import SimulationError

BACKEND_NAME: Final = "highway-env"

EGO_STEERING_LIMIT_RAD: Final = 0.7
"""Steering range of the ego, equal to the ``ControllerAction`` schema limit."""

ROAD_MARGIN_M: Final = 200.0
"""Extra road length beyond the farthest point any vehicle can reach."""

TIME_TOLERANCE_S: Final = 1e-9

# Lateral controller of scripted actors. The time constants are HighwayEnv's own
# ControlledVehicle defaults (TAU_LATERAL = 0.6 s, TAU_HEADING = 0.2 s).
_KP_LATERAL_PER_S: Final = 1.0 / 0.6
_KP_HEADING_PER_S: Final = 1.0 / 0.2
_MAX_ACTOR_STEERING_RAD: Final = math.pi / 3
_MAX_ACTOR_HEADING_RAD: Final = math.pi / 4
_MIN_STEERING_SPEED_MPS: Final = 0.5

RenderMode = Literal["rgb_array"]

EGO_COLOR: Final = (50, 200, 0)
"""Display colour of the ego in rendered images (HighwayEnv's ego green)."""
ACTOR_COLOR: Final = (100, 200, 255)
"""Display colour of traffic actors (HighwayEnv's blue). Crashed vehicles are red."""


def _wrap_angle(angle_rad: float) -> float:
    """Return ``angle_rad`` wrapped to [-pi, pi]."""
    return portable_math.atan2(portable_math.sin(angle_rad), portable_math.cos(angle_rad))


class _AutoTraceVehicle(Vehicle):  # type: ignore[misc]
    """A HighwayEnv kinematic vehicle with scenario geometry, speed limit and a zero-speed floor."""

    speed: float  # set by HighwayEnv; declared because HighwayEnv has no type information
    impact: np.ndarray | None  # likewise; the displacement of a collision

    def __init__(self, road: Road, actor_id: str, config: VehicleConfig, lane_y_m: float) -> None:
        super().__init__(
            road, [config.initial_position_m, lane_y_m], heading=0.0, speed=config.initial_speed_mps
        )
        self.actor_id = actor_id
        # Instance attributes override HighwayEnv's class defaults (5 m, 2 m, 40 m/s).
        self.LENGTH = config.length_m
        self.WIDTH = config.width_m
        self.MAX_SPEED = config.max_speed_mps
        self.diagonal = math.hypot(config.length_m, config.width_m)  # used for collision checks
        self.action = {"acceleration": 0.0, "steering": 0.0}
        self._display_color = EGO_COLOR if actor_id == EGO_ACTOR_ID else ACTOR_COLOR

    @property
    def color(self) -> tuple[int, int, int] | None:
        """Display colour; ``None`` after a crash so that HighwayEnv draws the vehicle red."""
        return None if self.crashed else self._display_color

    def step(self, dt: float) -> None:
        """Integrate one physics step, then floor the speed at zero (no reversing).

        This is ``Vehicle.step`` of HighwayEnv with portable trigonometry in place of
        numpy's, whose last digit depends on the platform and the processor.
        """
        self.clip_actions()
        slip_rad = portable_math.atan(0.5 * portable_math.tan(self.action["steering"]))
        course_rad = float(self.heading) + slip_rad
        direction = np.array([portable_math.cos(course_rad), portable_math.sin(course_rad)])
        self.position += self.speed * direction * dt
        if self.impact is not None:
            self.position += self.impact
            self.crashed = True
            self.impact = None
        self.heading += self.speed * portable_math.sin(slip_rad) / (self.LENGTH / 2) * dt
        self.speed += self.action["acceleration"] * dt
        self.on_state_update()
        if self.speed < 0.0:
            self.speed = 0.0


class _EgoVehicle(_AutoTraceVehicle):
    """The vehicle under test. Its command is set by HighwayEnv's ``ContinuousAction``."""


class _ScriptedActor(_AutoTraceVehicle):
    """A traffic vehicle that executes the speed and lane changes of the scenario.

    It computes its own acceleration and steering at every physics step, so scripted
    behaviour does not depend on the controller update rate.
    """

    def __init__(
        self,
        road: Road,
        actor_id: str,
        config: VehicleConfig,
        events: Sequence[AnyScenarioEvent],
        lane_width_m: float,
        time_step_s: float,
    ) -> None:
        super().__init__(road, actor_id, config, config.initial_lane_index * lane_width_m)
        own = [event for event in events if event.actor_id == actor_id]
        self._speed_events = [e for e in own if isinstance(e, SpeedChangeEvent)]
        self._lane_events = [e for e in own if isinstance(e, LaneChangeEvent)]
        self._lane_width_m = lane_width_m
        self._initial_lane = config.initial_lane_index
        self._time_step_s = time_step_s
        self._frame = 0

    def step(self, dt: float) -> None:
        """Set this step's command from the event script, then integrate."""
        time_s = self._frame * self._time_step_s
        if not self.crashed:  # after a crash HighwayEnv overrides the command itself
            self.action = {
                "acceleration": self._acceleration_command(time_s, dt),
                "steering": self._steering_command(time_s),
            }
        super().step(dt)
        self._frame += 1

    def _acceleration_command(self, time_s: float, dt: float) -> float:
        started = [e for e in self._speed_events if e.start_time_s <= time_s + TIME_TOLERANCE_S]
        if not started:
            return 0.0
        event = started[-1]  # the latest event wins if an earlier one has not finished
        # Approach the target at the scripted rate and land on it exactly.
        needed_mps2 = (event.target_speed_mps - self.speed) / dt
        return float(np.clip(needed_mps2, -event.acceleration_mps2, event.acceleration_mps2))

    def _lateral_reference(self, time_s: float) -> tuple[float, float]:
        """Return the reference lateral position and lateral speed at ``time_s``."""
        lane = self._initial_lane
        y_ref_m = lane * self._lane_width_m
        vy_ref_mps = 0.0
        for event in self._lane_events:
            if event.start_time_s > time_s + TIME_TOLERANCE_S:
                break
            start_y_m = lane * self._lane_width_m
            end_y_m = event.target_lane_index * self._lane_width_m
            progress = min(1.0, (time_s - event.start_time_s) / event.duration_s)
            # Smooth (raised-cosine) lateral profile with zero lateral speed at both ends.
            y_ref_m = (
                start_y_m
                + (end_y_m - start_y_m) * (1.0 - portable_math.cos(math.pi * progress)) / 2
            )
            vy_ref_mps = (
                (end_y_m - start_y_m)
                * math.pi
                / (2.0 * event.duration_s)
                * portable_math.sin(math.pi * progress)
            )
            lane = event.target_lane_index
        return y_ref_m, vy_ref_mps

    def _steering_command(self, time_s: float) -> float:
        if self.speed < _MIN_STEERING_SPEED_MPS:
            return 0.0
        y_ref_m, vy_ref_mps = self._lateral_reference(time_s)
        vy_desired_mps = vy_ref_mps + _KP_LATERAL_PER_S * (y_ref_m - float(self.position[1]))
        heading_ref_rad = float(
            np.clip(
                portable_math.atan2(vy_desired_mps, self.speed),
                -_MAX_ACTOR_HEADING_RAD,
                _MAX_ACTOR_HEADING_RAD,
            )
        )
        yaw_rate_rad_per_s = _KP_HEADING_PER_S * _wrap_angle(heading_ref_rad - self.heading)
        # Invert HighwayEnv's bicycle model:
        # yaw_rate = v sin(beta) / (L / 2) and tan(beta) = tan(delta) / 2.
        sin_beta = float(np.clip(yaw_rate_rad_per_s * (self.LENGTH / 2) / self.speed, -1.0, 1.0))
        steering_rad = portable_math.atan(2.0 * portable_math.tan(portable_math.asin(sin_beta)))
        return float(np.clip(steering_rad, -_MAX_ACTOR_STEERING_RAD, _MAX_ACTOR_STEERING_RAD))


class _ScenarioEnv(AbstractEnv):  # type: ignore[misc]
    """A HighwayEnv environment whose scene is built from a ``ScenarioConfig``."""

    def __init__(self, scenario: ScenarioConfig, render_mode: RenderMode | None) -> None:
        simulation = scenario.simulation
        self._scenario = scenario
        self._time_step_s = simulation.time_step_s
        self._frames_per_step = round(simulation.control_period_s / simulation.time_step_s)
        self._total_frames = self._frames_per_step * round(
            simulation.duration_s / simulation.control_period_s
        )
        self.frame = 0
        self.frames_in_last_step = 0
        config = {
            "observation": {"type": "Kinematics"},  # computed by HighwayEnv, unused by AutoTrace
            "action": {
                "type": "ContinuousAction",
                "acceleration_range": (
                    -scenario.ego.max_deceleration_mps2,
                    scenario.ego.max_acceleration_mps2,
                ),
                "steering_range": (-EGO_STEERING_LIMIT_RAD, EGO_STEERING_LIMIT_RAD),
                "longitudinal": True,
                "lateral": True,
                "clip": True,
            },
            "simulation_frequency": 1.0 / simulation.time_step_s,
            "policy_frequency": 1.0 / simulation.control_period_s,
            "offscreen_rendering": True,
            "real_time_rendering": False,
            "screen_width": 800,
            "screen_height": 200,
            "scaling": 5.0,
        }
        super().__init__(config=config, render_mode=render_mode)

    def _reset(self) -> None:
        scenario = self._scenario
        self.frame = 0
        self.frames_in_last_step = 0
        self.road = Road(network=self._make_network(), np_random=self.np_random)
        ego = _EgoVehicle(
            self.road,
            EGO_ACTOR_ID,
            scenario.ego,
            scenario.ego.initial_lane_index * scenario.lane_width_m,
        )
        actors = [
            _ScriptedActor(
                self.road,
                actor.actor_id,
                actor.vehicle,
                scenario.events,
                scenario.lane_width_m,
                self._time_step_s,
            )
            for actor in scenario.actors  # already sorted by actor_id
        ]
        self.vehicle = ego
        self.road.vehicles = [ego, *actors]

    def _make_network(self) -> RoadNetwork:
        scenario = self._scenario
        vehicles = [scenario.ego, *(actor.vehicle for actor in scenario.actors)]
        length_m = ROAD_MARGIN_M + max(
            v.initial_position_m + v.max_speed_mps * scenario.simulation.duration_s
            for v in vehicles
        )
        network = RoadNetwork()
        lane_count = scenario.lane_count
        for lane in range(lane_count):
            y_m = lane * scenario.lane_width_m
            line_types = [
                LineType.CONTINUOUS_LINE if lane == 0 else LineType.STRIPED,
                LineType.CONTINUOUS_LINE if lane == lane_count - 1 else LineType.NONE,
            ]
            network.add_lane(
                "start",
                "end",
                StraightLane(
                    [0.0, y_m], [length_m, y_m], width=scenario.lane_width_m, line_types=line_types
                ),
            )
        return network

    def step(self, action: Any) -> tuple[None, float, bool, bool, dict[str, Any]]:
        """Advance one control period and report termination.

        Unlike ``AbstractEnv.step`` this computes no HighwayEnv observation and no
        reward: AutoTrace reads vehicle state directly, and the pandas-based
        ``Kinematics`` observation took about 95 % of the run time.
        """
        self.time += 1.0 / self.config["policy_frequency"]
        self._simulate(action)
        return None, 0.0, self._is_terminated(), self._is_truncated(), {}

    def _simulate(self, action: Any = None) -> None:
        """Advance one control period: apply ``action`` once, then run the physics steps.

        Replaces HighwayEnv's loop, which derives the number of physics steps from a
        floating-point division of the two frequencies.
        """
        self.frames_in_last_step = 0
        for index in range(self._frames_per_step):
            if index == 0 and action is not None:
                self.action_type.act(action)  # zero-order hold for the rest of the period
            self.road.act()
            self.road.step(self._time_step_s)
            self.frame += 1
            self.steps += 1
            self.frames_in_last_step += 1
            if self.vehicle.crashed:
                break

    def _reward(self, action: Any) -> float:
        # Rewards are not used. Safety-relevant quantities are read from vehicle state.
        return 0.0

    def _is_terminated(self) -> bool:
        return bool(self.vehicle.crashed)

    def _is_truncated(self) -> bool:
        return self.frame >= self._total_frames


class HighwayEnvBackend:
    """Runs a scenario in HighwayEnv and reports true vehicle states.

    Use one backend for one run at a time; :meth:`reset` starts a new run and discards
    the previous one. The backend is a context manager that closes itself on exit.

    Args:
        render_mode: ``None`` (default) runs headless and never initialises a display.
            ``"rgb_array"`` additionally allows :meth:`render`, which draws offscreen.
    """

    def __init__(self, *, render_mode: RenderMode | None = None) -> None:
        if render_mode not in (None, "rgb_array"):
            raise ValueError(f"unsupported render_mode {render_mode!r}")
        self._render_mode = render_mode
        self._env: _ScenarioEnv | None = None
        self._scenario: ScenarioConfig | None = None
        self._step_index = 0
        self._done = True
        self._previous_speeds_mps: dict[str, float] = {}

    @property
    def name(self) -> str:
        """Name of the simulator, recorded in the run metadata."""
        return BACKEND_NAME

    @property
    def version(self) -> str:
        """Installed HighwayEnv version."""
        return version("highway-env")

    @property
    def done(self) -> bool:
        """Whether the current run has ended, by collision or by reaching its duration."""
        return self._done

    def reset(self, scenario: ScenarioConfig) -> WorldState:
        """Build ``scenario``, seed the simulator with its seed, and return the initial state.

        Raises:
            SimulationError: If HighwayEnv fails to build or reset the scene.
        """
        self.close()
        if self._render_mode == "rgb_array":
            _prepare_video_driver()
        try:
            env = _ScenarioEnv(scenario, self._render_mode)
            env.reset(seed=scenario.simulation.seed)
        except Exception as exc:
            raise SimulationError(f"HighwayEnv failed to reset scenario '{scenario.name}'") from exc
        self._env = env
        self._scenario = scenario
        self._step_index = 0
        self._done = False
        self._previous_speeds_mps = {}
        return self._world_state(elapsed_s=None)

    def step(self, action: ControllerAction) -> WorldState:
        """Apply ``action`` for one control period and return the resulting true state.

        Commands beyond the ego's acceleration, deceleration or steering limits are
        saturated at the limit, as an actuator would.

        Raises:
            SimulationError: If no run is active, the run has ended, or HighwayEnv fails.
        """
        env = self._require_env()
        if self._done:
            raise SimulationError("the run has ended; call reset() to start a new one")
        scenario = self._require_scenario()
        normalised = np.array(
            [
                _normalise(
                    action.acceleration_mps2,
                    -scenario.ego.max_deceleration_mps2,
                    scenario.ego.max_acceleration_mps2,
                ),
                _normalise(
                    action.steering_angle_rad, -EGO_STEERING_LIMIT_RAD, EGO_STEERING_LIMIT_RAD
                ),
            ]
        )
        try:
            _, _, terminated, truncated, _ = env.step(normalised)
        except Exception as exc:
            raise SimulationError(f"HighwayEnv failed at control step {self._step_index}") from exc
        self._step_index += 1
        self._done = bool(terminated or truncated)
        return self._world_state(
            elapsed_s=env.frames_in_last_step * scenario.simulation.time_step_s
        )

    def render(self) -> NDArray[np.uint8]:
        """Return an RGB image of the current scene, shape (height, width, 3).

        Raises:
            SimulationError: If the backend was created without ``render_mode="rgb_array"``,
                no run is active, or HighwayEnv returned no image.
        """
        if self._render_mode != "rgb_array":
            raise SimulationError('rendering needs HighwayEnvBackend(render_mode="rgb_array")')
        env = self._require_env()
        try:
            image = env.render()
        except Exception as exc:
            raise SimulationError("HighwayEnv failed to render") from exc
        if not isinstance(image, np.ndarray) or image.ndim != 3 or image.shape[2] != 3:
            raise SimulationError("HighwayEnv returned no RGB image")
        return image.astype(np.uint8, copy=False)

    def close(self) -> None:
        """Release the environment and its viewer. Safe to call more than once."""
        if self._env is not None:
            self._env.close()
        self._env = None
        self._done = True

    def __enter__(self) -> "HighwayEnvBackend":
        return self

    def __exit__(self, *exc_info: object) -> None:
        self.close()

    def _require_env(self) -> _ScenarioEnv:
        if self._env is None:
            raise SimulationError("no active run; call reset(scenario) first")
        return self._env

    def _require_scenario(self) -> ScenarioConfig:
        if self._scenario is None:
            raise SimulationError("no active run; call reset(scenario) first")
        return self._scenario

    def _world_state(self, elapsed_s: float | None) -> WorldState:
        """Read every vehicle's true state from HighwayEnv.

        Acceleration is the change in along-road speed over the last control step, so it
        includes the zero-speed floor and actuator saturation. It is 0 in the initial state.
        """
        env = self._require_env()
        scenario = self._require_scenario()
        states: list[ActorState] = []
        for vehicle in env.road.vehicles:
            speed_mps = _along_road_speed(vehicle)
            previous = self._previous_speeds_mps.get(vehicle.actor_id)
            if elapsed_s is None or previous is None or elapsed_s <= 0.0:
                acceleration_mps2 = 0.0
            else:
                acceleration_mps2 = (speed_mps - previous) / elapsed_s
            self._previous_speeds_mps[vehicle.actor_id] = speed_mps
            states.append(_actor_state(vehicle, speed_mps, acceleration_mps2))
        try:
            return WorldState(
                step_index=self._step_index,
                time_s=env.frame * scenario.simulation.time_step_s,
                ego=states[0],
                actors=tuple(states[1:]),
                collision=bool(env.vehicle.crashed),
            )
        except ValidationError as exc:
            raise SimulationError(
                f"HighwayEnv produced a state outside the schema at control step {self._step_index}"
            ) from exc


def _normalise(value: float, low: float, high: float) -> float:
    """Map ``value`` from [low, high] to HighwayEnv's [-1, 1] action range."""
    return 2.0 * (value - low) / (high - low) - 1.0


def _along_road_speed(vehicle: Any) -> float:
    """Return the vehicle's velocity component along the road (+x), floored at zero."""
    return max(0.0, float(vehicle.speed) * portable_math.cos(float(vehicle.heading)))


def _actor_state(vehicle: Any, speed_mps: float, acceleration_mps2: float) -> ActorState:
    x_m, y_m = (float(value) for value in vehicle.position)
    heading_rad = float(vehicle.heading)
    if not all(math.isfinite(v) for v in (x_m, y_m, heading_rad, speed_mps, acceleration_mps2)):
        raise SimulationError(f"HighwayEnv produced a non-finite state for '{vehicle.actor_id}'")
    try:
        return ActorState(
            actor_id=vehicle.actor_id,
            position_m=x_m,
            lateral_position_m=y_m,
            lane_index=int(vehicle.lane_index[2]),
            speed_mps=speed_mps,
            acceleration_mps2=acceleration_mps2,
            heading_rad=_wrap_angle(heading_rad),
        )
    except ValidationError as exc:
        raise SimulationError(
            f"HighwayEnv state of '{vehicle.actor_id}' is outside the schema"
        ) from exc


def _prepare_video_driver() -> None:
    """Make sure pygame can initialise a video driver for offscreen drawing.

    HighwayEnv's offscreen mode never opens a window, but pygame still needs a video
    driver. The platform default is tried first. If none is configured and the default
    fails, as on a Linux machine without a display, SDL's ``offscreen`` driver is tried.
    SDL's ``dummy`` driver is refused: HighwayEnv disables drawing under it and would
    return blank images.

    Raises:
        SimulationError: If no usable video driver is available.
    """
    import pygame  # HighwayEnv's rendering dependency; imported only when rendering

    configured = os.environ.get("SDL_VIDEODRIVER")
    if configured == "dummy":
        raise SimulationError(
            "SDL_VIDEODRIVER=dummy makes HighwayEnv render blank images; "
            "unset it or use 'offscreen'"
        )
    try:
        pygame.display.init()
        return
    except pygame.error as exc:
        if configured is not None:
            raise SimulationError(f"SDL video driver '{configured}' is not available") from exc
    os.environ["SDL_VIDEODRIVER"] = "offscreen"
    try:
        pygame.display.init()
    except pygame.error as exc:
        del os.environ["SDL_VIDEODRIVER"]
        raise SimulationError("no SDL video driver is available for offscreen rendering") from exc
