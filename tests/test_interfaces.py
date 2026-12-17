"""Tests that the interfaces can be implemented structurally, without inheritance."""

from collections.abc import Sequence

from autotrace_ai.ground_truth import (
    FaultConfig,
    GroundTruthTrace,
    SafetyEvaluation,
    TelemetryTable,
    WorldState,
)
from autotrace_ai.interfaces.blind import DrivingController
from autotrace_ai.interfaces.execution import (
    FaultInjector,
    ObservationProcessor,
    SafetyMetricEvaluator,
    SimulationBackend,
    TelemetryRecorder,
)
from autotrace_ai.schemas import (
    ControllerAction,
    ControllerConfig,
    ControllerStatus,
    ExperimentMetadata,
    Intervention,
    SafetyRequirement,
    ScenarioConfig,
    SimulationResult,
    TelemetrySample,
    TerminationReason,
    VehicleObservation,
)

# Minimal stand-ins. They inherit from nothing and contain no behaviour.


class StubBackend:
    name = "stub"
    version = "0"

    def reset(self, scenario: ScenarioConfig) -> WorldState:
        raise NotImplementedError

    def step(self, action: ControllerAction) -> WorldState:
        raise NotImplementedError

    def close(self) -> None:
        return None


class StubController:
    def reset(self, config: ControllerConfig, control_period_s: float) -> None:
        return None

    def act(self, observation: VehicleObservation) -> ControllerAction:
        return ControllerAction(acceleration_mps2=0.0)

    def status(self) -> ControllerStatus | None:
        return None


class StubObservationProcessor:
    def reset(self, scenario: ScenarioConfig) -> None:
        return None

    def observe(self, world: WorldState) -> VehicleObservation:
        return VehicleObservation(ego_speed_mps=world.ego.speed_mps, lead_detected=False)


class StubFaultInjector:
    def reset(
        self,
        fault: FaultConfig,
        scenario: ScenarioConfig,
        intervention: Intervention | None = None,
    ) -> None:
        return None

    def apply_to_observation(
        self, observation: VehicleObservation, time_s: float
    ) -> VehicleObservation:
        return observation

    def apply_to_action(self, action: ControllerAction, time_s: float) -> ControllerAction:
        return action


class StubRecorder:
    def start(self, metadata: ExperimentMetadata) -> None:
        return None

    def record(self, sample: TelemetrySample, world: WorldState) -> None:
        return None

    def finish(
        self, termination_reason: TerminationReason, collision_time_s: float | None
    ) -> tuple[SimulationResult, GroundTruthTrace]:
        raise NotImplementedError


class StubEvaluator:
    def evaluate(
        self, table: TelemetryTable, requirements: Sequence[SafetyRequirement]
    ) -> SafetyEvaluation:
        raise NotImplementedError


class NotABackend:
    def reset(self, scenario: ScenarioConfig) -> WorldState:
        raise NotImplementedError


def test_stubs_satisfy_the_protocols_at_runtime() -> None:
    assert isinstance(StubBackend(), SimulationBackend)
    assert isinstance(StubController(), DrivingController)
    assert isinstance(StubObservationProcessor(), ObservationProcessor)
    assert isinstance(StubFaultInjector(), FaultInjector)
    assert isinstance(StubRecorder(), TelemetryRecorder)
    assert isinstance(StubEvaluator(), SafetyMetricEvaluator)


def test_incomplete_class_does_not_satisfy_the_protocol() -> None:
    assert not isinstance(NotABackend(), SimulationBackend)


def test_stubs_satisfy_the_protocols_statically() -> None:
    # These assignments are checked by mypy; a signature mismatch fails type checking.
    backend: SimulationBackend = StubBackend()
    controller: DrivingController = StubController()
    processor: ObservationProcessor = StubObservationProcessor()
    injector: FaultInjector = StubFaultInjector()
    recorder: TelemetryRecorder = StubRecorder()
    evaluator: SafetyMetricEvaluator = StubEvaluator()
    assert all((backend, controller, processor, injector, recorder, evaluator))


def test_the_safety_evaluator_satisfies_its_protocol() -> None:
    from autotrace_ai.safety.evaluator import SafetyEvaluator

    evaluator: SafetyMetricEvaluator = SafetyEvaluator()
    assert isinstance(evaluator, SafetyMetricEvaluator)
