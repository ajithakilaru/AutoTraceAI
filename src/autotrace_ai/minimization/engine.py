"""The minimization of one failed scenario.

Order of work:

1. **Reproduce.** The original runs again. Unless its public telemetry is bit-identical,
   nothing is simplified.
2. **Reduce** actors (groups by lane first, then single ones), events (groups by actor
   first) and optional configuration with Delta Debugging, until a whole round removes
   nothing.
3. **Check** every remaining element on its own. Only this establishes 1-minimality.
4. **Round numbers**, if asked for, then repeat 2 and 3 on the changed scenario.

A candidate is validated before it is executed, runs with the original controller, seed and
hidden defect, and is accepted only if :func:`~autotrace_ai.minimization.predicate.differences`
finds none. Equal candidates are simulated once.
"""

from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from datetime import datetime
from typing import Final

from autotrace_ai import __version__
from autotrace_ai.counterfactual.engine import NotAFailureError, check_isolation, summarise
from autotrace_ai.hashing import model_hash, sha256_hex
from autotrace_ai.interfaces.blind import CounterfactualSimulator
from autotrace_ai.minimization.ddmin import ddmin
from autotrace_ai.minimization.numbers import parameters
from autotrace_ai.minimization.predicate import criterion_of, differences
from autotrace_ai.minimization.reductions import (
    Candidate,
    InvalidCandidateError,
    build,
    event_element,
    protected_elements,
    reducible_elements,
    whole_periods_s,
)
from autotrace_ai.schemas.failure import SignatureEventKind
from autotrace_ai.schemas.intervention import Intervention
from autotrace_ai.schemas.investigation import ObservedRun, RunSummary
from autotrace_ai.schemas.minimization import (
    AttemptOutcome,
    FailureCriterion,
    MinimizationAttempt,
    MinimizationConfig,
    MinimizationPhase,
    MinimizationResult,
    complexity_of,
    status_of,
)
from autotrace_ai.schemas.safety import Verdict
from autotrace_ai.schemas.scenario import ScenarioConfig
from autotrace_ai.schemas.telemetry import SimulationResult

_Unit = tuple[str, ...]
"""Elements that are removed or kept together."""

_REASON_LIMIT: Final = 500


class _BudgetExhaustedError(Exception):
    """A new simulation is needed and the total budget is used up."""


class _NumberBudgetExhaustedError(Exception):
    """A new simulation is needed and the budget for rounding numbers is used up."""


@dataclass(frozen=True)
class MinimizationOutcome:
    """The public result and the runs it is based on.

    Attributes:
        result: The minimization record.
        runs: Every derived run by identifier, the reproduction included.
        scenarios: The scenario of every derived run.
    """

    result: MinimizationResult
    runs: dict[str, ObservedRun]
    scenarios: dict[str, ScenarioConfig]


def minimization_id(original: RunSummary, config: MinimizationConfig) -> str:
    """Return the identifier that follows from the failed run, the settings and the version."""
    parts = (
        original.scenario_hash,
        original.telemetry_digest,
        *original.violated_requirement_ids,
        model_hash(config),
        __version__,
    )
    return "min-" + sha256_hex(":".join(str(part) for part in parts))[:12]


@dataclass
class _Search:
    """The current scenario, the runs made so far, and the record of every attempt."""

    identifier: str
    original: ScenarioConfig
    original_result: SimulationResult
    simulator: CounterfactualSimulator
    config: MinimizationConfig
    criterion: FailureCriterion
    protected: tuple[str, ...]
    horizon_s: float
    current: Candidate
    attempts: list[MinimizationAttempt] = field(default_factory=list)
    runs: dict[str, ObservedRun] = field(default_factory=dict)
    scenarios: dict[str, ScenarioConfig] = field(default_factory=dict)
    numbers: dict[tuple[str, str], float] = field(default_factory=dict)
    number_runs: int = 0
    _run_ids: dict[str, str] = field(default_factory=dict)
    _tried: dict[tuple[str, tuple[str, ...]], bool] = field(default_factory=dict)

    @property
    def current_hash(self) -> str:
        """Hash of the smallest scenario so far that preserves the failure."""
        return self.current.scenario.scenario_hash()

    def execute(self, scenario: ScenarioConfig, *, rounding: bool = False) -> tuple[str, bool]:
        """Run a scenario, or find the run of an equal one. Returns its id and if it is old.

        Raises:
            _BudgetExhaustedError: If the total budget does not allow the simulation.
            _NumberBudgetExhaustedError: If the budget for numbers does not.
        """
        key = scenario.scenario_hash()
        if key in self._run_ids:
            return self._run_ids[key], True
        if len(self.runs) >= self.config.max_simulations:
            raise _BudgetExhaustedError
        if rounding and self.number_runs >= self.config.max_numeric_simulations:
            raise _NumberBudgetExhaustedError
        run_id = f"{self.identifier}-r{len(self.runs):03}"
        run = self.simulator.run(scenario, Intervention(), run_id=run_id)
        check_isolation(scenario, self.original_result, run, run_id)
        self.number_runs += rounding
        self._run_ids[key] = run_id
        self.runs[run_id] = run
        self.scenarios[run_id] = scenario
        return run_id, False

    def build(self, removed: Sequence[str]) -> Candidate:
        """Build the current scenario without some more elements."""
        return build(
            self.original,
            self.current.removed | set(removed),
            self.numbers,
            self.protected,
            self.horizon_s,
        )

    def remove(self, elements: Sequence[str], phase: MinimizationPhase) -> bool:
        """Try to remove elements from the current scenario and return whether it worked."""
        wanted = tuple(e for e in elements if e not in self.current.removed)
        if not wanted:
            return True
        key = (self.current_hash, tuple(sorted(wanted)))
        if key not in self._tried:
            self._tried[key] = self._attempt(wanted, phase, lambda: self.build(wanted))
        return self._tried[key]

    def round(self, element: str, name: str, before: float, after: float) -> bool:
        """Try to replace one number of the current scenario."""
        self.numbers[element, name] = after

        def rounded() -> Candidate:
            candidate = self.build(())
            if candidate.removed != self.current.removed:
                raise InvalidCandidateError("another element would lose its purpose")
            return candidate

        accepted = False
        try:
            accepted = self._attempt(
                (element,), MinimizationPhase.NUMBERS, rounded, f"{name}: {before!r} to {after!r}"
            )
        finally:
            if not accepted:
                del self.numbers[element, name]
        return accepted

    def _attempt(
        self,
        elements: tuple[str, ...],
        phase: MinimizationPhase,
        make: Callable[[], Candidate],
        description: str = "",
    ) -> bool:
        candidate: Candidate | None = None
        run_id, reused = None, False
        reasons: tuple[str, ...]
        base = self.current_hash
        try:
            candidate = make()
        except InvalidCandidateError as exc:
            outcome, reasons = AttemptOutcome.REJECTED_INVALID, (str(exc)[:_REASON_LIMIT],)
        else:
            if candidate.scenario.scenario_hash() == base:
                self.current = candidate  # nothing there to remove, so nothing to record
                return True
            run_id, reused = self.execute(
                candidate.scenario, rounding=phase is MinimizationPhase.NUMBERS
            )
            run = self.runs[run_id]
            if run.verdict is Verdict.INVALID:
                outcome = AttemptOutcome.UNRESOLVED
                reasons = (run.error or "the run could not be judged",)
            else:
                reasons = differences(self.criterion, run)
                outcome = (
                    AttemptOutcome.REJECTED_FAILURE_CHANGED if reasons else AttemptOutcome.ACCEPTED
                )
        dependents = (
            () if candidate is None else candidate.removed - self.current.removed - set(elements)
        )
        self.attempts.append(
            MinimizationAttempt(
                attempt_id=f"{self.identifier}-a{len(self.attempts):03}",
                phase=phase,
                base_scenario_hash=base,
                elements=elements,
                dependent_elements=tuple(sorted(dependents)),
                description=description,
                candidate_scenario_hash=(
                    None if candidate is None else candidate.scenario.scenario_hash()
                ),
                outcome=outcome,
                run_id=run_id,
                reused_run=reused,
                reasons=reasons,
            )
        )
        if outcome is not AttemptOutcome.ACCEPTED:
            return False
        assert candidate is not None
        self.current = candidate
        return True

    def remaining(self) -> tuple[str, ...]:
        """Return the elements a rule could still remove from the current scenario."""
        found = []
        for element in reducible_elements(self.original, self.protected):
            if element in self.current.removed:
                continue
            try:
                candidate = self.build((element,))
            except InvalidCandidateError:
                found.append(element)
                continue
            if candidate.scenario.scenario_hash() != self.current_hash:
                found.append(element)
        return tuple(found)

    def reduce(self) -> None:
        """Remove elements until no single one can go, or stop at the budget."""
        lane = {f"actor:{a.actor_id}": a.vehicle.initial_lane_index for a in self.original.actors}
        owner = {event_element(e): e.actor_id for e in self.original.events}
        while True:
            before = self.current_hash
            left = reducible_elements(self.original, self.protected)
            actors = [e for e in left if e in lane]
            events = [e for e in left if e in owner]
            rest = [e for e in left if e.startswith("config:")]
            self._level(_grouped(actors, lane), MinimizationPhase.ACTORS)
            self._level(_grouped(events, owner), MinimizationPhase.EVENTS)
            self._level([(e,) for e in rest], MinimizationPhase.CONFIGURATION)
            if self.current_hash != before:
                continue
            for element in self.remaining():
                if self.remove((element,), MinimizationPhase.FINAL_CHECK):
                    break
            if self.current_hash == before:
                return

    def _level(self, groups: Sequence[_Unit], phase: MinimizationPhase) -> None:
        """Apply Delta Debugging to the groups, then to the single elements that are left."""
        singles = [(e,) for group in groups for e in group]
        for units in (list(groups), singles) if len(groups) < len(singles) else (singles,):
            here = [
                kept
                for unit in units
                if (kept := tuple(e for e in unit if e not in self.current.removed))
            ]

            def preserves(kept: list[_Unit], units: list[_Unit] = here) -> bool:
                return self.remove([e for unit in units if unit not in kept for e in unit], phase)

            ddmin(here, preserves)

    def round_numbers(self) -> bool:
        """Round the numbers of the remaining traffic. Returns whether all were tried."""
        try:
            for element, name, value, simpler in parameters(self.original, self.current.removed):
                for candidate in simpler:
                    if self.round(element, name, value, candidate):
                        break
        except _NumberBudgetExhaustedError:
            return False
        return True


def _grouped(elements: Sequence[str], group_of: dict[str, int] | dict[str, str]) -> list[_Unit]:
    groups: dict[int | str, list[str]] = {}
    for element in elements:
        groups.setdefault(group_of[element], []).append(element)
    return [tuple(group) for group in groups.values()]


def failure_horizon_s(
    original: ObservedRun, scenario: ScenarioConfig, config: MinimizationConfig
) -> float:
    """Return the time after which nothing is needed to show the original failure."""
    assert original.signature is not None
    last_s = max(
        event.time_s
        for event in original.signature.event_pattern
        if event.kind in (SignatureEventKind.REQUIREMENT_VIOLATION, SignatureEventKind.COLLISION)
    )
    return whole_periods_s(last_s + config.trailing_margin_s, scenario)


def minimize(
    scenario: ScenarioConfig,
    original: ObservedRun,
    simulator: CounterfactualSimulator,
    config: MinimizationConfig,
    *,
    created_at_utc: datetime,
) -> MinimizationOutcome:
    """Minimize the scenario of one failed run while preserving its failure.

    Neither ``scenario`` nor ``original`` is modified.

    Args:
        scenario: The public scenario of the original run.
        original: What is publicly known about the original run.
        simulator: Runs scenarios with the hidden defect of the original run.
        config: Budgets, tolerances and options.
        created_at_utc: Start of the minimization, recorded in the result.

    Raises:
        NotAFailureError: If the original run did not fail.
        InterventionIsolationError: If a run is not the requested scenario.
    """
    if original.result is None or original.signature is None:
        raise NotAFailureError(
            f"only failed runs can be minimized; the verdict is {original.verdict.value}"
        )
    if original.result.metadata.scenario_hash != scenario.scenario_hash():
        raise ValueError("the scenario is not the one of the original run")
    summary = summarise(original.result.metadata.run_id, original)
    criterion = criterion_of(original.signature, config.timing_tolerance_s)
    search = _Search(
        identifier=minimization_id(summary, config),
        original=scenario,
        original_result=original.result,
        simulator=simulator,
        config=config,
        criterion=criterion,
        protected=protected_elements(scenario, criterion),
        horizon_s=failure_horizon_s(original, scenario, config),
        current=Candidate(scenario, frozenset()),
    )
    repeated_id, _ = search.execute(scenario)
    again = summarise(repeated_id, search.runs[repeated_id])
    reproduced = again.model_copy(update={"run_id": summary.run_id}) == summary

    exhausted = False
    numbers_complete = False if config.simplify_numbers else None
    if reproduced:
        try:
            search.reduce()
            if config.simplify_numbers:
                numbers_complete = search.round_numbers()
                search.reduce()
        except _BudgetExhaustedError:
            exhausted = True

    minimized = search.current.scenario
    run_id, _ = search.execute(minimized)  # always known: the reproduction or an accepted run
    if minimized.scenario_hash() != scenario.scenario_hash():
        minimized = minimized.model_copy(
            update={
                "name": f"{scenario.name[:60]}_min",
                "description": f"Reduced from {scenario.name} "
                f"({scenario.scenario_hash()[:12]}) by {search.identifier}.",
            }
        )
    remaining = search.remaining()
    result = MinimizationResult(
        minimization_id=search.identifier,
        created_at_utc=created_at_utc,
        config=config,
        original=summary,
        reproduced=reproduced,
        criterion=criterion,
        failure_horizon_s=search.horizon_s,
        original_scenario=scenario,
        minimized_scenario=minimized,
        minimized_run=summarise(run_id, search.runs[run_id]),
        protected_elements=search.protected,
        remaining_elements=remaining,
        attempts=tuple(search.attempts),
        original_complexity=complexity_of(scenario, search.protected, search.horizon_s),
        minimized_complexity=complexity_of(minimized, search.protected, search.horizon_s),
        simulations_used=len(search.runs),
        budget_exhausted=exhausted,
        numbers_complete=numbers_complete,
        status=status_of(
            reproduced=reproduced,
            budget_exhausted=exhausted,
            minimized_scenario_hash=minimized.scenario_hash(),
            remaining_elements=remaining,
            attempts=search.attempts,
        ),
    )
    return MinimizationOutcome(result, dict(search.runs), dict(search.scenarios))
