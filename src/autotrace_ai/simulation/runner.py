"""The closed loop of simulator, sensor and controller for one run.

One iteration, at control step ``k``::

    observation_k = processor.observe(world_k)
    action_k      = controller.act(observation_k)
    record (world_k, observation_k, action_k, controller.status())
    stop if world_k is a collision or the scenario duration is reached
    world_{k+1}   = backend.step(action_k)

The telemetry and the true-state trace therefore have one entry per control step,
aligned by ``step_index``, including the final state. The action recorded with the
final state was computed but never applied, because the run ended there.

Fault injection is not part of the loop yet; every run is nominal.
"""

from collections.abc import Callable
from dataclasses import dataclass

from autotrace_ai.ground_truth.reference import GroundTruthTrace, WorldState
from autotrace_ai.hashing import model_hash
from autotrace_ai.interfaces.blind import DrivingController
from autotrace_ai.interfaces.execution import ObservationProcessor, SimulationBackend
from autotrace_ai.schemas.scenario import ScenarioConfig
from autotrace_ai.schemas.telemetry import EgoState, TelemetrySample, TerminationReason
from autotrace_ai.simulation.errors import SimulationError


@dataclass(frozen=True)
class RunOutcome:
    """Everything one run produced, kept in memory.

    ``samples`` is public telemetry. ``trace`` is private ground truth.
    """

    run_id: str
    samples: tuple[TelemetrySample, ...]
    trace: GroundTruthTrace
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
    on_state: Callable[[WorldState], None] | None = None,
) -> RunOutcome:
    """Run ``scenario`` to collision or completion.

    Args:
        scenario: The validated scenario.
        backend: Simulator adapter. The caller owns it and closes it.
        controller: Controller under test.
        observation_processor: Turns true state into the controller's observation.
        run_id: Identifier for the trace.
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
    collision_time_s: float | None
    while True:
        if world.step_index != len(states):
            raise SimulationError(
                f"backend returned step {world.step_index}, expected {len(states)}"
            )
        states.append(world)
        if on_state is not None:
            on_state(world)
        observation = observation_processor.observe(world)
        action = controller.act(observation)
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
        world = backend.step(action)

    return RunOutcome(
        run_id=run_id,
        samples=tuple(samples),
        trace=GroundTruthTrace(run_id=run_id, samples=tuple(states)),
        termination_reason=reason,
        collision_time_s=collision_time_s,
    )
