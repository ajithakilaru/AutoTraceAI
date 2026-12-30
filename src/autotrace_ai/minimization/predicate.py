"""The failure preservation predicate: is this still the same failure?

A collision is not enough. The candidate must violate the same requirements, with the same
vehicle, after the same scripted event of that vehicle, with the same sequence of emergency
braking and violations, and after about the same delay. A collision with another vehicle, or
with the same one in another episode of the scenario, is a different failure.

Controller state changes are left out of the sequence on purpose: they also react to traffic
that has nothing to do with the failure, and would keep irrelevant actors in the scenario.
"""

from typing import Final

from autotrace_ai.schemas.failure import (
    FAILURE_MODE_BY_METRIC,
    FailureSignature,
    SignatureEvent,
    SignatureEventKind,
)
from autotrace_ai.schemas.investigation import ObservedRun
from autotrace_ai.schemas.minimization import FailureCriterion, TriggerEvent
from autotrace_ai.schemas.safety import SafetyMetric, Verdict

_TIME_TOLERANCE_S: Final = 1e-9
_SEQUENCE_KINDS: Final = (
    SignatureEventKind.AEB_ACTIVATED,
    SignatureEventKind.AEB_RELEASED,
    SignatureEventKind.REQUIREMENT_VIOLATION,
    SignatureEventKind.COLLISION,
)


def _primary_violation(signature: FailureSignature) -> SignatureEvent:
    """Return the first violation of the signature's failure mode."""
    for event in signature.event_pattern:
        if (
            event.kind is SignatureEventKind.REQUIREMENT_VIOLATION
            and FAILURE_MODE_BY_METRIC[SafetyMetric(event.detail)] is signature.failure_mode
            and event.actor_id == signature.affected_actor_id
        ):
            return event
    raise ValueError("the failure signature has no event for its most severe violation")


def _label(event: SignatureEvent) -> str:
    parts = (event.kind.value, event.requirement_id, event.actor_id)
    return ":".join(part for part in parts if part is not None)


def criterion_of(signature: FailureSignature, timing_tolerance_s: float) -> FailureCriterion:
    """Derive what must be preserved from the signature of a failed run.

    Raises:
        ValueError: If the signature has no event pattern to compare with.
    """
    violation = _primary_violation(signature)
    trigger = None
    for event in signature.event_pattern:  # in time order, so the last one stays
        if (
            event.kind is SignatureEventKind.SCENARIO_EVENT
            and event.actor_id is not None
            and event.actor_id == signature.affected_actor_id
            and event.time_s <= violation.time_s + _TIME_TOLERANCE_S
        ):
            trigger = TriggerEvent(
                actor_id=event.actor_id, event_type=event.detail, time_s=event.time_s
            )
    start_s = 0.0 if trigger is None else trigger.time_s
    return FailureCriterion(
        failure_mode=signature.failure_mode,
        violated_requirement_ids=signature.violated_requirement_ids,
        affected_actor_id=signature.affected_actor_id,
        trigger=trigger,
        delay_s=violation.time_s - start_s,
        event_sequence=tuple(
            _label(event)
            for event in signature.event_pattern
            if event.kind in _SEQUENCE_KINDS
            and start_s - _TIME_TOLERANCE_S <= event.time_s <= violation.time_s + _TIME_TOLERANCE_S
        ),
        timing_tolerance_s=timing_tolerance_s,
    )


def differences(criterion: FailureCriterion, run: ObservedRun) -> tuple[str, ...]:
    """Return how the failure of ``run`` differs from ``criterion``; empty if it is preserved."""
    if run.verdict is not Verdict.FAIL or run.signature is None:
        return (f"the verdict is {run.verdict.value}",)
    found = criterion_of(run.signature, criterion.timing_tolerance_s)
    problems = [
        f"{name} is {_text(got)} instead of {_text(wanted)}"
        for name, got, wanted in (
            ("the failure mode", found.failure_mode.value, criterion.failure_mode.value),
            (
                "the set of violated requirements",
                found.violated_requirement_ids,
                criterion.violated_requirement_ids,
            ),
            ("the affected actor", found.affected_actor_id, criterion.affected_actor_id),
            ("the event sequence", found.event_sequence, criterion.event_sequence),
        )
        if got != wanted
    ]
    limit_s = criterion.timing_tolerance_s + _TIME_TOLERANCE_S
    before, after = criterion.trigger, found.trigger
    if (before is None) != (after is None) or (
        before is not None
        and after is not None
        and (
            (before.actor_id, before.event_type) != (after.actor_id, after.event_type)
            or abs(before.time_s - after.time_s) > limit_s
        )
    ):
        problems.append(f"the triggering event is {_trigger(after)} instead of {_trigger(before)}")
    if abs(found.delay_s - criterion.delay_s) > limit_s:
        problems.append(
            f"the violation comes {found.delay_s:.2f} s after the trigger "
            f"instead of {criterion.delay_s:.2f} s"
        )
    return tuple(problems)


def _text(value: str | tuple[str, ...] | None) -> str:
    return (", ".join(value) if isinstance(value, tuple) else value) or "none"


def _trigger(event: TriggerEvent | None) -> str:
    return (
        "none"
        if event is None
        else f"{event.event_type} of {event.actor_id} at {event.time_s:.2f} s"
    )
