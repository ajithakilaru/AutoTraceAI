"""The closed loop of simulator, sensor and controller for one run.

One iteration, at control step ``k`` and time ``t_k``::

    true_k      = processor.observe(world_k)                    # fault-free sensor
    perceived_k = injector.apply_to_observation(true_k, t_k)    # observation faults
    command_k   = controller.act(perceived_k)                   # blind controller
    applied_k   = injector.apply_to_action(command_k, t_k)      # actuation faults
    record public (world_k ego motion, perceived_k, command_k, controller.status())
    record private (world_k) and (true_k, perceived_k, command_k, applied_k)
    stop if world_k is a collision or the scenario duration is reached
    world_{k+1} = backend.step(applied_k)

Without an injector, ``perceived_k = true_k`` and ``applied_k = command_k``. The
telemetry, the true-state trace and the signal trace have one entry per control step,
aligned by ``step_index``, including the final state. The action recorded with the
final state was computed but never applied, because the run ended there.

The public telemetry holds what the controller saw and commanded, never the true
observation or the applied command: those would reveal a fault.
"""

from collections.abc import Callable
from dataclasses import dataclass

from autotrace_ai.ground_truth.reference import (
    GroundTruthTrace,
    SignalSample,
    SignalTrace,
    WorldState,
)
from autotrace_ai.hashing import model_hash
from autotrace_ai.interfaces.blind import DrivingController
from autotrace_ai.interfaces.execution import (
    FaultInjector,
    ObservationProcessor,
    SimulationBackend,
)
from autotrace_ai.schemas.scenario import ScenarioConfig
from autotrace_ai.schemas.telemetry import EgoState, TelemetrySample, TerminationReason
from autotrace_ai.simulation.errors import SimulationError


@dataclass(frozen=True)
class RunOutcome:
    """Everything one run produced, kept in memory.

    ``samples`` is public telemetry. ``trace`` (true kinematics) and ``signals`` (true
    and perceived controller signals) are private ground truth.
    """

    run_id: str
    samples: tuple[TelemetrySample, ...]
    trace: GroundTruthTrace
    signals: SignalTrace
    termination_reason: TerminationReason
    collision_time_s: float | None

    @property
    def final_state(self) -> WorldState:
        """The true state at the end of the run."""
        return self.trace.samples[-1]

    @property
    def trace_digest(self) -> str:
        """SHA-256 of the true-state trace, independent of the run identifier.

        Floats are serialised exactly (shortest round-trip form), so two runs have the
        same digest only if every recorded position, speed, acceleration, heading and
        collision flag is bit-identical. Used to check reproducibility across machines.
        """
        return model_hash(self.trace, exclude={"run_id"})

    def step_digests(self) -> tuple[str, ...]:
        """SHA-256 of each recorded true state, to locate the first step where runs differ."""
        return tuple(model_hash(state) for state in self.trace.samples)


def run_scenario(
    scenario: ScenarioConfig,
    backend: SimulationBackend,
    controller: DrivingController,
    observation_processor: ObservationProcessor,
    *,
    run_id: str,
    fault_injector: FaultInjector | None = None,
    on_state: Callable[[WorldState], None] | None = None,
) -> RunOutcome:
    """Run ``scenario`` to collision or completion.

    Args:
        scenario: The validated scenario. It is not modified.
        backend: Simulator adapter. The caller owns it and closes it.
        controller: Controller under test.
        observation_processor: Turns true state into the fault-free observation.
        run_id: Identifier for the trace.
        fault_injector: Fault layer between sensor, controller and vehicle. The caller
            resets it for this run, with the fault and any intervention, because only
            the caller holds the fault configuration. ``None`` runs without the layer.
        on_state: Called with every true state, for example to render a frame.

    Raises:
        SimulationError: If the simulator fails or returns an inconsistent sequence.
    """
    simulation = scenario.simulation
    total_steps = round(simulation.duration_s / simulation.control_period_s)
    controller.reset(scenario.controller, simulation.control_period_s)
    observation_processor.reset(scenario)

    world = backend.reset(scenario)
    states: list[WorldState] = []
    samples: list[TelemetrySample] = []
    signals: list[SignalSample] = []
    collision_time_s: float | None
    while True:
        if world.step_index != len(states):
            raise SimulationError(
                f"backend returned step {world.step_index}, expected {len(states)}"
            )
        states.append(world)
        if on_state is not None:
            on_state(world)
        true_observation = observation_processor.observe(world)
        observation = (
            true_observation
            if fault_injector is None
            else fault_injector.apply_to_observation(true_observation, world.time_s)
        )
        action = controller.act(observation)
        applied_action = (
            action
            if fault_injector is None
            else fault_injector.apply_to_action(action, world.time_s)
        )
        signals.append(
            SignalSample(
                step_index=world.step_index,
                time_s=world.time_s,
                true_observation=true_observation,
                perceived_observation=observation,
                commanded_action=action,
                applied_action=applied_action,
            )
        )
        samples.append(
            TelemetrySample(
                step_index=world.step_index,
                time_s=world.time_s,
                ego=EgoState(
                    position_m=world.ego.position_m,
                    lane_index=world.ego.lane_index,
                    speed_mps=world.ego.speed_mps,
                    acceleration_mps2=world.ego.acceleration_mps2,
                ),
                observation=observation,
                action=action,
                controller_status=controller.status(),
            )
        )
        if world.collision:
            reason, collision_time_s = TerminationReason.COLLISION, world.time_s
            break
        if world.step_index >= total_steps:
            reason, collision_time_s = TerminationReason.COMPLETED, None
            break
        world = backend.step(applied_action)

    return RunOutcome(
        run_id=run_id,
        samples=tuple(samples),
        trace=GroundTruthTrace(run_id=run_id, samples=tuple(states)),
        signals=SignalTrace(run_id=run_id, samples=tuple(signals)),
        termination_reason=reason,
        collision_time_s=collision_time_s,
    )
