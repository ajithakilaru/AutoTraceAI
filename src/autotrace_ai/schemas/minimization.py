"""Public schemas of a scenario minimization: what must be preserved, attempts and result.

The rules for the complexity measure (:func:`complexity_of`) and for the claim that a result
may make (:func:`status_of`) are pure functions next to the schemas. The result applies them
again whenever it is created or loaded, so a claim of 1-minimality that the recorded attempts
do not prove is rejected.

No status claims a globally smallest scenario. That would need every subset to be tried.
"""

from collections.abc import Collection, Sequence
from enum import StrEnum
from typing import Annotated, Final, Literal, Self

from pydantic import AwareDatetime, Field, StringConstraints, model_validator

from autotrace_ai.schemas.base import (
    MAX_SCENARIO_DURATION_S,
    ActorId,
    RunId,
    Sha256Hex,
    StrictModel,
)
from autotrace_ai.schemas.failure import FailureMode
from autotrace_ai.schemas.investigation import RunSummary
from autotrace_ai.schemas.safety import RequirementId
from autotrace_ai.schemas.scenario import ScenarioConfig, VehicleConfig

ElementId = Annotated[str, StringConstraints(pattern=r"^[a-z][a-z0-9_:.@+-]{0,119}$")]

TRAILING_TIME: Final = "config:trailing_time"
"""The element that stands for simulated time after the failure."""

_TIME_TOLERANCE_S: Final = 1e-9

OPTIONAL_VEHICLE_FIELDS: Final = tuple(
    name for name, info in VehicleConfig.model_fields.items() if not info.is_required()
)
"""Vehicle settings with a default. A traffic actor that departs from one is more complex."""


class MinimizationConfig(StrictModel):
    """Settings of a minimization. The defaults are project-specific research assumptions."""

    schema_version: Literal[1] = Field(default=1, description="Schema version.")
    max_simulations: int = Field(
        default=100,
        ge=1,
        le=1000,
        description="Most simulations to run in total, the reproduction included.",
    )
    timing_tolerance_s: float = Field(
        default=0.5,
        ge=0.0,
        le=10.0,
        description="Largest accepted shift of the triggering event and of the delay from it "
        "to the violation.",
    )
    trailing_margin_s: float = Field(
        default=1.0,
        ge=0.0,
        le=30.0,
        description="Simulated time to keep after the last violation of the original.",
    )
    simplify_numbers: bool = Field(
        default=False,
        description="Whether to round numerical parameters after the structural reduction.",
    )
    max_numeric_simulations: int = Field(
        default=40,
        ge=1,
        le=1000,
        description="Most simulations for rounding numbers. They also count towards "
        "max_simulations.",
    )


class TriggerEvent(StrictModel):
    """The last scripted event of the affected actor before the violation."""

    actor_id: ActorId = Field(description="The affected actor.")
    event_type: str = Field(max_length=64, description="speed_change or lane_change.")
    time_s: float = Field(
        ge=0.0, le=MAX_SCENARIO_DURATION_S, description="When it started in the original run."
    )


class FailureCriterion(StrictModel):
    """What a simplified scenario must reproduce to count as the same failure."""

    failure_mode: FailureMode = Field(description="Most severe violation.")
    violated_requirement_ids: tuple[RequirementId, ...] = Field(
        min_length=1, description="Exactly these requirements must be violated."
    )
    affected_actor_id: ActorId | None = Field(
        description="Vehicle involved in the most severe violation. Null if there is none."
    )
    trigger: TriggerEvent | None = Field(
        description="Scripted event the failure follows. Null if the affected actor had none "
        "before the violation, or if no actor is involved."
    )
    delay_s: float = Field(
        ge=0.0,
        le=MAX_SCENARIO_DURATION_S,
        description="Time from the trigger, or from the start without one, to the most severe "
        "violation.",
    )
    event_sequence: tuple[str, ...] = Field(
        min_length=1,
        description="AEB activations and releases, violations and the collision from the "
        "trigger to the most severe violation, with the actors involved, in order.",
    )
    timing_tolerance_s: float = Field(
        ge=0.0, le=10.0, description="Accepted shift of the trigger and of the delay."
    )


class ScenarioComplexity(StrictModel):
    """Size of a scenario, counted in elements that a minimization could remove."""

    optional_actors: int = Field(
        ge=0, description="Traffic actors that are neither principal nor the affected actor."
    )
    events: int = Field(ge=0, description="Scripted events, essential ones included.")
    configuration_elements: int = Field(
        ge=0,
        description="Lanes beyond the first, optional settings that differ from their default, "
        "and 1 if the scenario runs on long after the failure.",
    )

    @property
    def total(self) -> int:
        """Unweighted sum of the three counts."""
        return self.optional_actors + self.events + self.configuration_elements


def nondefault_settings(scenario: ScenarioConfig) -> tuple[str, ...]:
    """Return the element identifiers of optional settings that differ from their default.

    The ego, the controller, the requirements, the seed and the time steps are the test
    subject and the test method, and are never counted or changed.
    """
    found = []
    if scenario.lane_width_m != ScenarioConfig.model_fields["lane_width_m"].default:
        found.append("config:lane_width_m")
    for actor in scenario.actors:
        for name in OPTIONAL_VEHICLE_FIELDS:
            if getattr(actor.vehicle, name) != VehicleConfig.model_fields[name].default:
                found.append(f"config:{actor.actor_id}.{name}")
    return tuple(found)


def complexity_of(
    scenario: ScenarioConfig, protected_elements: Collection[str], failure_horizon_s: float
) -> ScenarioComplexity:
    """Return the complexity of ``scenario``.

    Args:
        scenario: The scenario to measure.
        protected_elements: Elements that must stay; decides which actors are optional.
        failure_horizon_s: Time after which nothing is needed for the failure.
    """
    runs_on = scenario.simulation.duration_s > failure_horizon_s + _TIME_TOLERANCE_S
    return ScenarioComplexity(
        optional_actors=sum(
            f"actor:{a.actor_id}" not in protected_elements for a in scenario.actors
        ),
        events=len(scenario.events),
        configuration_elements=scenario.lane_count
        - 1
        + len(nondefault_settings(scenario))
        + int(runs_on),
    )


class MinimizationPhase(StrEnum):
    """Part of the search that made an attempt."""

    ACTORS = "actors"
    EVENTS = "events"
    CONFIGURATION = "configuration"
    FINAL_CHECK = "final_check"
    """Single removals from the result, to establish 1-minimality."""
    NUMBERS = "numbers"
    """Rounding of a numerical parameter. Not a reduction rule."""


class AttemptOutcome(StrEnum):
    """What happened to a candidate scenario."""

    ACCEPTED = "accepted"
    """The failure is preserved; the search continues from the candidate."""
    REJECTED_INVALID = "rejected_invalid"
    """Not a valid, feasible scenario with every protected element. Never executed."""
    REJECTED_FAILURE_CHANGED = "rejected_failure_changed"
    """Executed, but it passes or fails differently."""
    UNRESOLVED = "unresolved"
    """The run could not be executed or judged, so nothing is known."""


class MinimizationAttempt(StrictModel):
    """One candidate simplification."""

    attempt_id: RunId = Field(description="Identifier of the attempt.")
    phase: MinimizationPhase = Field(description="Part of the search.")
    base_scenario_hash: Sha256Hex = Field(description="Scenario that was simplified.")
    elements: tuple[ElementId, ...] = Field(
        min_length=1, description="Elements to remove, or the number to round."
    )
    dependent_elements: tuple[ElementId, ...] = Field(
        default=(), description="Elements that had to go with them, e.g. a removed actor's events."
    )
    description: str = Field(default="", max_length=200, description="Old and new number, if any.")
    candidate_scenario_hash: Sha256Hex | None = Field(
        description="The simplified scenario. Null if it is not valid."
    )
    outcome: AttemptOutcome = Field(description="What happened.")
    run_id: RunId | None = Field(description="Run that decided it. Null if never executed.")
    reused_run: bool = Field(
        default=False, description="Whether the run was made for an earlier, equal candidate."
    )
    reasons: tuple[str, ...] = Field(
        default=(), description="Why it was not accepted. Empty exactly if it was."
    )

    @model_validator(mode="after")
    def _check_parts(self) -> Self:
        accepted = self.outcome is AttemptOutcome.ACCEPTED
        if accepted == bool(self.reasons):
            raise ValueError("reasons are needed exactly if the attempt was not accepted")
        executed = self.outcome is not AttemptOutcome.REJECTED_INVALID
        if executed != (self.run_id is not None):
            raise ValueError("a run is needed exactly if the candidate was valid")
        if executed and self.candidate_scenario_hash is None:
            raise ValueError("an executed candidate needs its scenario hash")
        return self


class MinimizationStatus(StrEnum):
    """What may be claimed about the size of the result. None claims a global minimum."""

    ONE_MINIMAL = "one_minimal"
    """1-minimal under the implemented reduction rules: no single remaining element can be
    removed. Removing several at once, or a rule that does not exist, might still work."""
    LOCALLY_MINIMIZED = "locally_minimized"
    """The search finished, but for some element it is unknown whether it can go."""
    INCOMPLETE_BUDGET = "incomplete_budget"
    """The simulation budget ran out first. The result fails as required, but may shrink."""
    NOT_REPRODUCED = "not_reproduced"
    """The original failure did not repeat bit for bit, so nothing was simplified."""


def status_of(
    *,
    reproduced: bool,
    budget_exhausted: bool,
    minimized_scenario_hash: str,
    remaining_elements: Sequence[str],
    attempts: Sequence[MinimizationAttempt],
) -> MinimizationStatus:
    """Return the strongest claim that the recorded attempts prove."""
    if not reproduced:
        return MinimizationStatus.NOT_REPRODUCED
    needed = {
        attempt.elements[0]
        for attempt in attempts
        if attempt.base_scenario_hash == minimized_scenario_hash
        and len(attempt.elements) == 1
        and attempt.phase is not MinimizationPhase.NUMBERS
        and attempt.outcome
        in (AttemptOutcome.REJECTED_INVALID, AttemptOutcome.REJECTED_FAILURE_CHANGED)
    }
    if set(remaining_elements) <= needed:
        return MinimizationStatus.ONE_MINIMAL
    if budget_exhausted:
        return MinimizationStatus.INCOMPLETE_BUDGET
    return MinimizationStatus.LOCALLY_MINIMIZED


class MinimizationResult(StrictModel):
    """The public record of one minimization."""

    schema_version: Literal[1] = Field(default=1, description="Schema version.")
    minimization_id: RunId = Field(description="Follows from the failed run and the settings.")
    created_at_utc: AwareDatetime = Field(description="Start of the minimization.")
    config: MinimizationConfig = Field(description="Settings.")
    original: RunSummary = Field(description="The failed run.")
    reproduced: bool = Field(description="Whether it repeated bit for bit.")
    criterion: FailureCriterion = Field(description="What had to be preserved.")
    failure_horizon_s: float = Field(
        ge=0.0,
        le=MAX_SCENARIO_DURATION_S,
        description="Time after which nothing is needed for the failure.",
    )
    original_scenario: ScenarioConfig = Field(description="The scenario before.")
    minimized_scenario: ScenarioConfig = Field(description="The scenario after.")
    minimized_run: RunSummary = Field(
        description="Run of the minimized scenario; the reproduction if nothing was accepted."
    )
    protected_elements: tuple[ElementId, ...] = Field(description="Elements never removed.")
    remaining_elements: tuple[ElementId, ...] = Field(
        description="Unprotected elements that are still in the minimized scenario."
    )
    attempts: tuple[MinimizationAttempt, ...] = Field(description="Every candidate, in order.")
    original_complexity: ScenarioComplexity = Field(description="Complexity before.")
    minimized_complexity: ScenarioComplexity = Field(description="Complexity after.")
    simulations_used: int = Field(ge=1, description="Simulations run, reproduction included.")
    budget_exhausted: bool = Field(description="Whether a wanted simulation was not allowed.")
    numbers_complete: bool | None = Field(
        description="Whether every number was tried within the budget. Null if not requested."
    )
    status: MinimizationStatus = Field(description="What may be claimed about the result.")

    @model_validator(mode="after")
    def _check_claims(self) -> Self:
        current = self.original_scenario.scenario_hash()
        if self.original.scenario_hash != current:
            raise ValueError("the original run is not of the original scenario")
        for attempt in self.attempts:
            if attempt.base_scenario_hash != current:
                raise ValueError(f"{attempt.attempt_id} does not start from the current scenario")
            if attempt.outcome is AttemptOutcome.ACCEPTED:
                assert attempt.candidate_scenario_hash is not None  # checked by the attempt
                current = attempt.candidate_scenario_hash
        if self.minimized_scenario.scenario_hash() != current:
            raise ValueError("the accepted attempts do not lead to the minimized scenario")
        if self.reproduced and self.minimized_run.scenario_hash != current:
            raise ValueError("the minimized run is not of the minimized scenario")
        for scenario, complexity in (
            (self.original_scenario, self.original_complexity),
            (self.minimized_scenario, self.minimized_complexity),
        ):
            if complexity != complexity_of(
                scenario, self.protected_elements, self.failure_horizon_s
            ):
                raise ValueError("the complexity does not follow from the scenario")
        if self.simulations_used > self.config.max_simulations:
            raise ValueError("more simulations than the budget allows")
        expected = status_of(
            reproduced=self.reproduced,
            budget_exhausted=self.budget_exhausted,
            minimized_scenario_hash=current,
            remaining_elements=self.remaining_elements,
            attempts=self.attempts,
        )
        if self.status is not expected:
            raise ValueError(
                f"status {self.status.value} does not follow from the attempts, "
                f"which show {expected.value}"
            )
        return self
