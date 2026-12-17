"""Building the public :class:`~autotrace_ai.schemas.FailureSignature` of a failed run.

The signature is safe for a blind diagnosis. Its content comes from:

* the scenario (scripted events and the actors they move), which is public;
* the public telemetry (controller states, AEB activation, measured ego speed and
  deceleration);
* the oracle's requirement outcomes: which requirement was violated, when, and which
  vehicle was involved. No true distance, true relative speed or metric value is copied.
"""

from typing import Final

from autotrace_ai.ground_truth.evaluation import RequirementStatus, SafetyEvaluation
from autotrace_ai.ground_truth.telemetry import TelemetryTable
from autotrace_ai.schemas.failure import (
    FAILURE_MODE_BY_METRIC,
    FailureSignature,
    SignatureEvent,
    SignatureEventKind,
)
from autotrace_ai.schemas.safety import Verdict
from autotrace_ai.schemas.telemetry import SimulationResult

_KIND_ORDER: Final = tuple(SignatureEventKind)
_TIME_TOLERANCE_S: Final = 1e-9


def event_pattern(
    evaluation: SafetyEvaluation, table: TelemetryTable, result: SimulationResult
) -> tuple[SignatureEvent, ...]:
    """Return the observable events of a run and its violations, in time order."""
    events: list[SignatureEvent] = []
    for row in table.rows:
        for label in row.events_started:
            actor_id, event_type = label.split(":")
            events.append(
                SignatureEvent(
                    time_s=row.time_s,
                    kind=SignatureEventKind.SCENARIO_EVENT,
                    actor_id=actor_id,
                    detail=event_type,
                )
            )
    previous_state = None
    previous_aeb = False
    for sample in result.samples:
        status = sample.controller_status
        if status is None:
            continue
        if status.state != previous_state:
            events.append(
                SignatureEvent(
                    time_s=sample.time_s,
                    kind=SignatureEventKind.CONTROLLER_STATE,
                    detail=status.state.value,
                )
            )
        if status.aeb_active != previous_aeb:
            kind = (
                SignatureEventKind.AEB_ACTIVATED
                if status.aeb_active
                else SignatureEventKind.AEB_RELEASED
            )
            events.append(SignatureEvent(time_s=sample.time_s, kind=kind))
        previous_state, previous_aeb = status.state, status.aeb_active
    for outcome in evaluation.requirement_results:
        if outcome.first_violation_time_s is not None:
            events.append(
                SignatureEvent(
                    time_s=outcome.first_violation_time_s,
                    kind=SignatureEventKind.REQUIREMENT_VIOLATION,
                    actor_id=outcome.actor_id,
                    detail=outcome.metric.value,
                    requirement_id=outcome.requirement_id,
                )
            )
    metrics = evaluation.metrics
    if metrics is not None and metrics.collision_time_s is not None:
        events.append(
            SignatureEvent(
                time_s=metrics.collision_time_s,
                kind=SignatureEventKind.COLLISION,
                actor_id=metrics.collision_actor_id,
            )
        )
    return tuple(
        sorted(
            events,
            key=lambda event: (
                event.time_s,
                _KIND_ORDER.index(event.kind),
                event.actor_id or "",
                event.detail,
                event.requirement_id or "",
            ),
        )
    )


def failure_signature(
    evaluation: SafetyEvaluation, table: TelemetryTable, result: SimulationResult
) -> FailureSignature | None:
    """Return the public signature of a failed run, or ``None`` unless the verdict is fail.

    Raises:
        ValueError: If the evaluation, table and result belong to different runs.
    """
    if not (evaluation.run_id == table.run_id == result.metadata.run_id):
        raise ValueError("the evaluation, table and result belong to different runs")
    if evaluation.verdict is not Verdict.FAIL or evaluation.first_violation_time_s is None:
        return None
    violated = [
        outcome
        for outcome in evaluation.requirement_results
        if outcome.status is RequirementStatus.VIOLATED
        and outcome.first_violation_time_s is not None
    ]
    worst = min(
        violated,
        key=lambda outcome: (
            FAILURE_MODE_BY_METRIC[outcome.metric].severity_rank,
            outcome.first_violation_time_s,
            outcome.requirement_id,
        ),
    )
    first_time_s = evaluation.first_violation_time_s
    at_violation = [s for s in result.samples if s.time_s <= first_time_s + _TIME_TOLERANCE_S]
    sample = at_violation[-1] if at_violation else result.samples[0]
    peak_deceleration_mps2 = max(0.0, -min(s.ego.acceleration_mps2 for s in result.samples))
    return FailureSignature(
        run_id=evaluation.run_id,
        scenario_hash=evaluation.scenario_hash,
        scenario_type=result.metadata.scenario_type,
        failure_mode=FAILURE_MODE_BY_METRIC[worst.metric],
        violated_requirement_ids=tuple(sorted(outcome.requirement_id for outcome in violated)),
        first_violation_time_s=first_time_s,
        affected_actor_id=worst.actor_id,
        ego_speed_at_violation_mps=sample.ego.speed_mps,
        peak_deceleration_mps2=min(peak_deceleration_mps2, 15.0),
        event_pattern=event_pattern(evaluation, table, result),
    )
