"""Recording a run as a telemetry table, after checking that the run is consistent.

The table has one row per control step, so it is sampled at the control rate
``1 / control_period_s``. It joins three records of the run, aligned by
``step_index``: the public :class:`~autotrace_ai.schemas.SimulationResult` (what the
controller observed, requested and reported), the true-state
:class:`~autotrace_ai.ground_truth.GroundTruthTrace` (positions, speeds,
accelerations, collision) and, if given, the
:class:`~autotrace_ai.ground_truth.SignalTrace` (fault-free sensor values and the
command that reached the vehicle). Scenario events come from the scenario itself.
"""

import itertools
from collections.abc import Sequence
from typing import Final

from autotrace_ai.ground_truth.reference import GroundTruthTrace, SignalTrace, WorldState
from autotrace_ai.ground_truth.telemetry import TelemetryRow, TelemetryTable
from autotrace_ai.safety.geometry import VehicleSize, find_target, nearest_actor
from autotrace_ai.schemas.base import EGO_ACTOR_ID
from autotrace_ai.schemas.safety import SafetyEvaluationConfig
from autotrace_ai.schemas.scenario import ScenarioConfig
from autotrace_ai.schemas.telemetry import SimulationResult, TelemetrySample, TerminationReason

TIME_TOLERANCE_S: Final = 1e-6
"""Tolerance when comparing times of the different records and with the schedule."""


class TelemetryConsistencyError(ValueError):
    """The records of a run do not fit together, so the run cannot be judged.

    Attributes:
        problems: Every inconsistency found.
    """

    def __init__(self, problems: Sequence[str]) -> None:
        self.problems = tuple(problems)
        super().__init__("inconsistent run: " + "; ".join(self.problems))


def vehicle_sizes(scenario: ScenarioConfig) -> dict[str, VehicleSize]:
    """Return the length and width of every vehicle of ``scenario``, by actor identifier."""
    sizes = {EGO_ACTOR_ID: VehicleSize(scenario.ego.length_m, scenario.ego.width_m)}
    for actor in scenario.actors:
        sizes[actor.actor_id] = VehicleSize(actor.vehicle.length_m, actor.vehicle.width_m)
    return sizes


def consistency_problems(
    scenario: ScenarioConfig,
    result: SimulationResult,
    trace: GroundTruthTrace,
    signals: SignalTrace | None = None,
) -> list[str]:
    """Return every reason why the records of a run do not fit together.

    Checked: the run and scenario identities; one entry per control step in every
    record, at the same times; sampling at the control period (only the last interval
    of a collision run may be shorter, by whole physics steps); the termination reason
    against the true collision flag; that a completed run reached the scenario's
    duration; and that every vehicle in the trace belongs to the scenario.
    """
    problems: list[str] = []
    metadata = result.metadata
    if metadata.run_id != trace.run_id:
        problems.append(f"run ids differ: result '{metadata.run_id}', trace '{trace.run_id}'")
    if signals is not None and signals.run_id != trace.run_id:
        problems.append(f"run ids differ: signals '{signals.run_id}', trace '{trace.run_id}'")
    if metadata.scenario_hash != scenario.scenario_hash():
        problems.append("the result was produced by a different scenario (hash differs)")
    lengths = {"result": len(result.samples), "trace": len(trace.samples)}
    if signals is not None:
        lengths["signals"] = len(signals.samples)
    if len(set(lengths.values())) != 1:
        problems.append(
            "records have different lengths: "
            + ", ".join(f"{name} {count}" for name, count in lengths.items())
        )
        return problems
    for sample, world in zip(result.samples, trace.samples, strict=True):
        if abs(sample.time_s - world.time_s) > TIME_TOLERANCE_S:
            problems.append(f"result and trace times differ at step {world.step_index}")
            break
    if signals is not None:
        for signal, world in zip(signals.samples, trace.samples, strict=True):
            if abs(signal.time_s - world.time_s) > TIME_TOLERANCE_S:
                problems.append(f"signal and trace times differ at step {world.step_index}")
                break

    simulation = scenario.simulation
    states = trace.samples
    collided = states[-1].collision
    for previous, current in itertools.pairwise(states):
        interval_s = current.time_s - previous.time_s
        is_last = current is states[-1]
        steps = interval_s / simulation.time_step_s
        whole_steps = abs(steps - round(steps)) < 1e-6
        shortened = is_last and collided and interval_s < simulation.control_period_s
        regular = abs(interval_s - simulation.control_period_s) <= TIME_TOLERANCE_S
        if not (regular or (shortened and whole_steps)):
            problems.append(
                f"irregular sampling at step {current.step_index}: {interval_s:.6g} s instead "
                f"of the control period {simulation.control_period_s:g} s"
            )
            break
    early = [world.step_index for world in states[:-1] if world.collision]
    if early:
        problems.append(f"collision flagged before the last sample, at step {early[0]}")
    reason = result.termination_reason
    if (reason is TerminationReason.COLLISION) != collided:
        problems.append(f"termination reason '{reason.value}' contradicts the true collision flag")
    if (
        reason is TerminationReason.COLLISION
        and result.collision_time_s is not None
        and abs(result.collision_time_s - states[-1].time_s) > TIME_TOLERANCE_S
    ):
        problems.append("the collision time is not the time of the last sample")
    if (
        reason is TerminationReason.COMPLETED
        and states[-1].time_s < simulation.duration_s - TIME_TOLERANCE_S
    ):
        problems.append(
            f"the run is truncated: it completed at {states[-1].time_s:g} s, before the "
            f"scenario duration of {simulation.duration_s:g} s"
        )
    known = set(vehicle_sizes(scenario))
    unknown = sorted({actor.actor_id for world in states for actor in world.actors} - known)
    if unknown:
        problems.append(f"the trace contains vehicles not in the scenario: {', '.join(unknown)}")
    return problems


def _events_started(scenario: ScenarioConfig, times_s: Sequence[float]) -> list[tuple[str, ...]]:
    """Return, per sample, the scripted events that started since the previous sample."""
    labels: list[list[str]] = [[] for _ in times_s]
    for event in scenario.events:
        for k, time_s in enumerate(times_s):
            after_previous = k == 0 or event.start_time_s > times_s[k - 1] + TIME_TOLERANCE_S
            if after_previous and event.start_time_s <= time_s + TIME_TOLERANCE_S:
                labels[k].append(f"{event.actor_id}:{event.event_type}")
                break
    return [tuple(sorted(row)) for row in labels]


def _row(
    world: WorldState,
    sample: TelemetrySample,
    signal_index: int,
    signals: SignalTrace | None,
    sizes: dict[str, VehicleSize],
    margin_m: float,
    events: tuple[str, ...],
) -> TelemetryRow:
    target = find_target(world, sizes, margin_m)
    observation = sample.observation
    status = sample.controller_status
    ideal_distance_m = ideal_relative_mps = applied_mps2 = None
    if signals is not None:
        signal = signals.samples[signal_index]
        ideal_distance_m = signal.true_observation.lead_distance_m
        ideal_relative_mps = signal.true_observation.lead_relative_speed_mps
        applied_mps2 = signal.applied_action.acceleration_mps2
    return TelemetryRow(
        step_index=world.step_index,
        time_s=world.time_s,
        ego_position_m=world.ego.position_m,
        ego_lateral_position_m=world.ego.lateral_position_m,
        ego_lane_index=world.ego.lane_index,
        ego_heading_rad=world.ego.heading_rad,
        ego_speed_mps=world.ego.speed_mps,
        ego_acceleration_mps2=world.ego.acceleration_mps2,
        target_id=None if target is None else target.actor.actor_id,
        target_position_m=None if target is None else target.actor.position_m,
        target_lateral_position_m=None if target is None else target.actor.lateral_position_m,
        target_speed_mps=None if target is None else target.actor.speed_mps,
        target_acceleration_mps2=None if target is None else target.actor.acceleration_mps2,
        true_distance_m=None if target is None else target.clearance_m,
        true_relative_velocity_mps=(
            None if target is None else target.actor.speed_mps - world.ego.speed_mps
        ),
        ideal_distance_m=ideal_distance_m,
        ideal_relative_velocity_mps=ideal_relative_mps,
        observed_lead_detected=observation.lead_detected,
        observed_distance_m=observation.lead_distance_m,
        observed_relative_velocity_mps=observation.lead_relative_speed_mps,
        requested_acceleration_mps2=sample.action.acceleration_mps2,
        applied_acceleration_mps2=applied_mps2,
        controller_state=None if status is None else status.state,
        aeb_active=None if status is None else status.aeb_active,
        collision=world.collision,
        collision_actor_id=nearest_actor(world, sizes) if world.collision else None,
        events_started=events,
    )


def build_telemetry(
    scenario: ScenarioConfig,
    result: SimulationResult,
    trace: GroundTruthTrace,
    signals: SignalTrace | None = None,
    *,
    config: SafetyEvaluationConfig | None = None,
) -> TelemetryTable:
    """Return the telemetry table of a run.

    Args:
        scenario: The scenario that was run.
        result: The run's public record.
        trace: The run's true-state trace.
        signals: The run's signal trace; without it the ideal-sensor and applied-command
            columns are null.
        config: Oracle settings; ``lateral_overlap_margin_m`` decides which vehicle is
            the ego's target. The defaults if ``None``.

    Raises:
        TelemetryConsistencyError: If the records do not fit together.
    """
    problems = consistency_problems(scenario, result, trace, signals)
    if problems:
        raise TelemetryConsistencyError(problems)
    settings = config or SafetyEvaluationConfig()
    sizes = vehicle_sizes(scenario)
    times_s = [world.time_s for world in trace.samples]
    events = _events_started(scenario, times_s)
    rows = tuple(
        _row(world, sample, k, signals, sizes, settings.lateral_overlap_margin_m, events[k])
        for k, (world, sample) in enumerate(zip(trace.samples, result.samples, strict=True))
    )
    return TelemetryTable(
        run_id=trace.run_id,
        scenario_hash=result.metadata.scenario_hash,
        sampling_period_s=scenario.simulation.control_period_s,
        physics_time_step_s=scenario.simulation.time_step_s,
        rows=rows,
    )
