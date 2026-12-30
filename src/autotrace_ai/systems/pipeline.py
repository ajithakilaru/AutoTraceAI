"""The configurable pipeline, and construction of the software of a system version."""

from collections import deque

from autotrace_ai.control.controller import AccAebController
from autotrace_ai.ground_truth.reference import WorldState
from autotrace_ai.interfaces.blind import DrivingController
from autotrace_ai.interfaces.execution import ObservationProcessor
from autotrace_ai.schemas.scenario import ControllerConfig, ScenarioConfig
from autotrace_ai.schemas.system import GapMethod, Pipeline, SystemVersion
from autotrace_ai.schemas.telemetry import ControllerAction, ControllerStatus, VehicleObservation
from autotrace_ai.simulation.observation import IdealLeadObservationProcessor


class LeadObservationPipeline:
    """Lead observation with a configurable gap method and speed smoothing.

    With bumper-to-bumper gaps and a window of one step it reports exactly what
    :class:`IdealLeadObservationProcessor` reports.

    Args:
        gap_method: How the gap is computed. Centre to centre is an intentional defect:
            the controller takes the value for a bumper-to-bumper gap and drives too close.
        relative_speed_window_steps: Length of the moving average of the relative speed. A
            long window is an intentional defect: the average lags behind a braking lead.
    """

    def __init__(self, gap_method: GapMethod, relative_speed_window_steps: int) -> None:
        self._sensor = IdealLeadObservationProcessor()
        self._gap_method = gap_method
        self._speeds_mps: deque[float] = deque(maxlen=relative_speed_window_steps)

    def reset(self, scenario: ScenarioConfig) -> None:
        """Prepare for a new run and forget earlier speeds."""
        self._sensor.reset(scenario)
        self._speeds_mps.clear()

    def observe(self, world: WorldState) -> VehicleObservation:
        """Return the processed observation of ``world``."""
        observation = self._sensor.observe(world)
        gap_m, speed_mps = observation.lead_distance_m, observation.lead_relative_speed_mps
        if gap_m is None or speed_mps is None:
            self._speeds_mps.clear()
            return observation
        if self._gap_method is GapMethod.CENTRE_TO_CENTRE:
            gap_m = min(
                actor.position_m - world.ego.position_m
                for actor in world.actors
                if actor.lane_index == world.ego.lane_index
                and actor.position_m > world.ego.position_m
            )
        self._speeds_mps.append(speed_mps)
        if len(self._speeds_mps) > 1:
            speed_mps = sum(self._speeds_mps) / len(self._speeds_mps)
        return observation.model_copy(
            update={"lead_distance_m": gap_m, "lead_relative_speed_mps": speed_mps}
        )


class BrakeQueueController:
    """Sends brake commands through a first-in, first-out queue of fixed length.

    One value enters and one leaves per control step, so every brake command, also that of
    emergency braking, takes effect ``queue_steps`` steps late. Drive commands skip the
    queue. Any positive length is an intentional defect.

    Args:
        controller: The controller whose commands are sent.
        queue_steps: Length of the queue; 0 passes everything on at once.
    """

    def __init__(self, controller: DrivingController, queue_steps: int) -> None:
        self._controller = controller
        self._queue_steps = queue_steps
        self._queue_mps2: deque[float] = deque()

    def reset(self, config: ControllerConfig, control_period_s: float) -> None:
        """Prepare for a new run with an empty queue, which means no braking."""
        self._controller.reset(config, control_period_s)
        self._queue_mps2 = deque([0.0] * self._queue_steps)

    def act(self, observation: VehicleObservation) -> ControllerAction:
        """Return the controller's drive command and the brake command that is due."""
        action = self._controller.act(observation)
        wanted_mps2 = action.acceleration_mps2
        self._queue_mps2.append(min(wanted_mps2, 0.0))
        sent_mps2 = max(wanted_mps2, 0.0) + self._queue_mps2.popleft()
        if sent_mps2 == wanted_mps2:
            return action
        return action.model_copy(update={"acceleration_mps2": sent_mps2})

    def status(self) -> ControllerStatus | None:
        """Return the state of the controller before the queue."""
        return self._controller.status()


def build_system(version: SystemVersion) -> tuple[DrivingController, ObservationProcessor]:
    """Return a fresh controller and observation processor of ``version``."""
    if version.pipeline is Pipeline.BASIC:
        return AccAebController(), IdealLeadObservationProcessor()
    return (
        BrakeQueueController(AccAebController(), version.brake_queue_steps),
        LeadObservationPipeline(version.gap_method, version.relative_speed_window_steps),
    )
