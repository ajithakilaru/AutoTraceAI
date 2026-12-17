"""Interfaces of the execution loop and the safety oracle. These see ground truth.

One control step of a run is, in order::

    world = backend.step(applied_action)                 # true state
    ideal = observation_processor.observe(world)         # what a perfect sensor sees
    observation = fault_injector.apply_to_observation(ideal, world.time_s)
    action = controller.act(observation)                 # the controller is blind
    applied_action = fault_injector.apply_to_action(action, world.time_s)
    recorder.record(sample, world)                       # public and private channels

Only the backend knows which simulator is running. Everything after it works on the
simulator-independent schemas.
"""

from collections.abc import Sequence
from typing import Protocol, runtime_checkable

from autotrace_ai.ground_truth.evaluation import SafetyEvaluation
from autotrace_ai.ground_truth.faults import FaultConfig
from autotrace_ai.ground_truth.reference import GroundTruthTrace, WorldState
from autotrace_ai.ground_truth.telemetry import TelemetryTable
from autotrace_ai.schemas.intervention import Intervention
from autotrace_ai.schemas.safety import SafetyRequirement
from autotrace_ai.schemas.scenario import ScenarioConfig
from autotrace_ai.schemas.telemetry import (
    ControllerAction,
    ExperimentMetadata,
    SimulationResult,
    TelemetrySample,
    TerminationReason,
    VehicleObservation,
)


@runtime_checkable
class SimulationBackend(Protocol):
    """Adapter around one simulator, for example HighwayEnv or CARLA.

    The adapter converts between the simulator's own units and coordinate frames and
    the SI, road-aligned :class:`WorldState`. No simulator type crosses this interface.
    """

    @property
    def name(self) -> str:
        """Name of the simulator, recorded in the run metadata."""
        ...

    @property
    def version(self) -> str:
        """Version of the simulator, recorded in the run metadata."""
        ...

    def reset(self, scenario: ScenarioConfig) -> WorldState:
        """Build the scenario, seed the simulator and return the initial true state."""
        ...

    def step(self, action: ControllerAction) -> WorldState:
        """Apply ``action`` to the ego for one control period and return the new state."""
        ...

    def close(self) -> None:
        """Release simulator resources."""
        ...


@runtime_checkable
class ObservationProcessor(Protocol):
    """Derives the fault-free controller observation from true simulator state."""

    def reset(self, scenario: ScenarioConfig) -> None:
        """Prepare for a new run of ``scenario``."""
        ...

    def observe(self, world: WorldState) -> VehicleObservation:
        """Return what an ideal sensor would report for ``world``."""
        ...


@runtime_checkable
class FaultInjector(Protocol):
    """Applies the configured fault to observations and commands.

    Only the execution layer holds an injector. It is never passed to the controller
    or to a blind component, because it carries the hidden fault configuration.
    """

    def reset(
        self,
        fault: FaultConfig,
        scenario: ScenarioConfig,
        intervention: Intervention | None = None,
    ) -> None:
        """Prepare for a new run and clear all buffers.

        With a nominal ``fault`` the injector changes nothing. Components restored by
        ``intervention`` behave nominally whatever ``fault`` says.
        """
        ...

    def apply_to_observation(
        self, observation: VehicleObservation, time_s: float
    ) -> VehicleObservation:
        """Return the observation the controller will receive at ``time_s``."""
        ...

    def apply_to_action(self, action: ControllerAction, time_s: float) -> ControllerAction:
        """Return the command that actually reaches the vehicle at ``time_s``."""
        ...


@runtime_checkable
class TelemetryRecorder(Protocol):
    """Collects a run on two separate channels: public telemetry and true kinematics."""

    def start(self, metadata: ExperimentMetadata) -> None:
        """Begin recording a run described by ``metadata``."""
        ...

    def record(self, sample: TelemetrySample, world: WorldState) -> None:
        """Store one control step: ``sample`` publicly, ``world`` privately."""
        ...

    def finish(
        self, termination_reason: TerminationReason, collision_time_s: float | None
    ) -> tuple[SimulationResult, GroundTruthTrace]:
        """End the run and return the public result and the private trace."""
        ...


@runtime_checkable
class SafetyMetricEvaluator(Protocol):
    """Deterministic safety oracle.

    It judges requirements against the true kinematics in a telemetry table, so that an
    observation fault cannot hide a violation. It receives no fault label. It uses no
    ML and no LLM. Missing or invalid data must lead to the verdict ``invalid``, never
    to ``pass``.
    """

    def evaluate(
        self, table: TelemetryTable, requirements: Sequence[SafetyRequirement]
    ) -> SafetyEvaluation:
        """Return the metrics, one result per requirement and the verdict of the run."""
        ...
