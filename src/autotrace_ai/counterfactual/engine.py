"""The counterfactual investigation of one failed run.

Order of work:

1. **Reproduce.** The original scenario runs again with nothing changed. Unless the public
   telemetry is bit-identical, nothing is tested: a difference could no longer be
   attributed to an intervention.
2. **State hypotheses** from the original's telemetry.
3. **Repair.** Each hypothesis is tested by one run of the *same* scenario object, and so
   the same initial conditions, scripted traffic, controller and seed, with its components
   restored to nominal. The simulator recomputes the closed loop; no recorded trajectory
   is replayed, so every vehicle can respond to what changes.
4. **Repair pairs**, if asked for and if no single repair removed the failure.
5. **Change the environment**, if asked for, as context.

Every returned run is checked for isolation before it is used as evidence. A request that
was already simulated is answered from memory. The original run is never written to.

:class:`InvestigationSession` holds the steps. :func:`investigate` drives it to the end; a
caller that wants to decide after every run, such as the agent, uses the session itself.
"""

from collections.abc import Collection, Sequence
from dataclasses import dataclass, field
from datetime import datetime

from autotrace_ai import __version__
from autotrace_ai.counterfactual.environment import changed_scenario
from autotrace_ai.counterfactual.hypotheses import generate_hypotheses, pair_hypotheses
from autotrace_ai.counterfactual.strategies import make_strategy
from autotrace_ai.hashing import model_hash, sha256_hex
from autotrace_ai.interfaces.blind import CounterfactualSimulator
from autotrace_ai.schemas.dataset import CounterfactualExperiment, FindingStatus
from autotrace_ai.schemas.intervention import EnvironmentChange, ExperimentPurpose, Intervention
from autotrace_ai.schemas.investigation import (
    Conclusion,
    Evidence,
    EvidenceEffect,
    Finding,
    Hypothesis,
    HypothesisKind,
    InvestigationConfig,
    InvestigationResult,
    InvestigationTermination,
    ObservedRun,
    RunLink,
    RunSummary,
    conclusion_of,
    effect_of,
    status_of,
)
from autotrace_ai.schemas.safety import Verdict
from autotrace_ai.schemas.scenario import ScenarioConfig
from autotrace_ai.schemas.telemetry import SimulationResult


class NotAFailureError(ValueError):
    """The run to investigate did not fail."""


class InterventionIsolationError(RuntimeError):
    """A counterfactual run differs from the original in more than what was requested."""


class BudgetExhaustedError(Exception):
    """A new simulation is needed and the budget is used up."""


@dataclass(frozen=True)
class InvestigationOutcome:
    """The public result and the runs it is based on.

    Attributes:
        result: The investigation record.
        runs: Every derived run by identifier, the reproduction included.
        scenarios: The scenario of every derived run.
    """

    result: InvestigationResult
    runs: dict[str, ObservedRun]
    scenarios: dict[str, ScenarioConfig]


def telemetry_digest(result: SimulationResult) -> str:
    """Return the hash of a run's public telemetry, without its identifier and metadata."""
    return model_hash(result, exclude={"metadata"})


def summarise(run_id: str, run: ObservedRun) -> RunSummary:
    """Return the public outcome and telemetry figures of a run."""
    result, signature = run.result, run.signature
    samples = () if result is None else result.samples
    gaps = [s.observation.lead_distance_m for s in samples]
    statuses = [(s.time_s, s.controller_status) for s in samples if s.controller_status is not None]
    ttcs = [status.perceived_ttc_s for _, status in statuses]
    decelerations = [max(0.0, -s.ego.acceleration_mps2) for s in samples]
    return RunSummary(
        run_id=run_id,
        scenario_hash=None if result is None else result.metadata.scenario_hash,
        seed=None if result is None else result.metadata.seed,
        verdict=run.verdict,
        failure_mode=None if signature is None else signature.failure_mode,
        violated_requirement_ids=() if signature is None else signature.violated_requirement_ids,
        first_violation_time_s=None if signature is None else signature.first_violation_time_s,
        collision_time_s=None if result is None else result.collision_time_s,
        telemetry_digest=None if result is None else telemetry_digest(result),
        min_observed_distance_m=min((g for g in gaps if g is not None), default=None),
        min_perceived_ttc_s=min((t for t in ttcs if t is not None), default=None),
        peak_deceleration_mps2=max(decelerations, default=None),
        final_speed_mps=samples[-1].ego.speed_mps if samples else None,
        first_aeb_time_s=next((t for t, status in statuses if status.aeb_active), None),
    )


def first_difference_s(a: SimulationResult, b: SimulationResult) -> float | None:
    """Return the first time at which two public telemetry records differ, if they do."""
    for one, other in zip(a.samples, b.samples, strict=False):
        if one != other:
            return other.time_s
    if len(a.samples) != len(b.samples):
        return min(a.samples[-1].time_s, b.samples[-1].time_s)
    return None


def investigation_id(original: RunSummary, config: InvestigationConfig) -> str:
    """Return the identifier that follows from the failed run, the settings and the version."""
    parts = (
        original.scenario_hash,
        original.telemetry_digest,
        *original.violated_requirement_ids,
        model_hash(config),
        __version__,
    )
    return "inv-" + sha256_hex(":".join(str(part) for part in parts))[:12]


def check_isolation(
    scenario: ScenarioConfig, original: SimulationResult, run: ObservedRun, run_id: str
) -> None:
    """Check that a run is the requested scenario on the same software as the original.

    Raises:
        InterventionIsolationError: If anything else differs.
    """
    if run.result is None:
        return
    metadata, reference = run.result.metadata, original.metadata
    expected = {
        "run_id": (metadata.run_id, run_id),
        "scenario_hash": (metadata.scenario_hash, scenario.scenario_hash()),
        "seed": (metadata.seed, reference.seed),
        "backend": (
            (metadata.backend_name, metadata.backend_version),
            (reference.backend_name, reference.backend_version),
        ),
    }
    if metadata.scenario_hash == reference.scenario_hash:
        expected["initial ego state"] = (run.result.samples[0].ego, original.samples[0].ego)
    different = [name for name, (got, wanted) in expected.items() if got != wanted]
    if different:
        raise InterventionIsolationError(
            f"run {run_id} is not isolated; it differs in: {', '.join(different)}"
        )


@dataclass
class _Ledger:
    """Runs the requests of one investigation within its budget and records them."""

    investigation_id: str
    original_id: str
    original: SimulationResult
    simulator: CounterfactualSimulator
    budget: int
    created_at_utc: datetime
    experiments: list[CounterfactualExperiment] = field(default_factory=list)
    runs: dict[str, ObservedRun] = field(default_factory=dict)
    scenarios: dict[str, ScenarioConfig] = field(default_factory=dict)
    unusable: int = 0
    _known: dict[tuple[str, Intervention], str] = field(default_factory=dict)

    @property
    def used(self) -> int:
        """Simulations requested so far."""
        return len(self.runs)

    def execute(
        self,
        scenario: ScenarioConfig,
        purpose: ExperimentPurpose,
        *,
        hypothesis_id: str | None = None,
        intervention: Intervention | None = None,
        change: EnvironmentChange | None = None,
    ) -> tuple[CounterfactualExperiment, ObservedRun]:
        """Run a request, or answer it from an identical earlier one.

        Raises:
            BudgetExhaustedError: If a new simulation is needed and the budget is used up.
        """
        restored = intervention or Intervention()
        key = (scenario.scenario_hash(), restored)
        run_id = self._known.get(key)
        reused = run_id is not None
        number = len(self.experiments)
        if run_id is None:
            if self.used >= self.budget:
                raise BudgetExhaustedError
            run_id = f"{self.investigation_id}-r{number:02}"
            run = self.simulator.run(scenario, restored, run_id=run_id)
            check_isolation(scenario, self.original, run, run_id)
            self._known[key] = run_id
            self.runs[run_id] = run
            self.scenarios[run_id] = scenario
            self.unusable += run.verdict is Verdict.INVALID
        experiment = CounterfactualExperiment(
            experiment_id=f"{self.investigation_id}-e{number:02}",
            investigation_id=self.investigation_id,
            original_run_id=self.original_id,
            purpose=purpose,
            hypothesis_id=hypothesis_id,
            intervention=restored,
            environment_change=change,
            reused_run=reused,
            counterfactual_run_id=run_id,
            created_at_utc=self.created_at_utc,
        )
        self.experiments.append(experiment)
        return experiment, self.runs[run_id]


def _evidence(
    experiment: CounterfactualExperiment,
    original: RunSummary,
    original_result: SimulationResult,
    run: ObservedRun,
) -> Evidence:
    assert experiment.hypothesis_id is not None  # set for every experiment but the reproduction
    assert experiment.counterfactual_run_id is not None
    counterfactual = summarise(experiment.counterfactual_run_id, run)
    effect = effect_of(original, counterfactual)
    before = set(original.violated_requirement_ids)
    after = set(counterfactual.violated_requirement_ids)
    usable = effect is not EvidenceEffect.UNUSABLE
    return Evidence(
        experiment_id=experiment.experiment_id,
        hypothesis_id=experiment.hypothesis_id,
        purpose=experiment.purpose,
        original=original,
        counterfactual=counterfactual,
        effect=effect,
        resolved_requirement_ids=tuple(sorted(before - after)) if usable else (),
        introduced_requirement_ids=tuple(sorted(after - before)),
        first_telemetry_difference_time_s=(
            None
            if not usable or run.result is None
            else first_difference_s(original_result, run.result)
        ),
    )


_REASONS = {
    EvidenceEffect.FAILURE_REMOVED: "With the repair the run passes every requirement.",
    EvidenceEffect.FAILURE_REDUCED: "With the repair the run still fails, but less severely, "
    "on fewer requirements or later.",
    EvidenceEffect.FAILURE_CHANGED: "With the repair the failure improves in one respect and "
    "gets worse in another.",
    EvidenceEffect.FAILURE_REMAINS: "The repair changes the run, but alone it does "
    "not improve the failure.",
    EvidenceEffect.NO_CHANGE: "The repair changes nothing: the telemetry is bit-identical.",
    EvidenceEffect.UNUSABLE: "The repaired run could not be executed or judged.",
}


_ALL_NOMINAL_REASONS = {
    EvidenceEffect.FAILURE_REMOVED: "With every component nominal the run passes.",
    EvidenceEffect.FAILURE_REDUCED: "With every component nominal the run still fails, but less "
    "severely, on fewer requirements or later.",
    EvidenceEffect.FAILURE_CHANGED: "With every component nominal the run fails differently.",
    EvidenceEffect.FAILURE_REMAINS: "With every component nominal the run fails no less.",
    EvidenceEffect.NO_CHANGE: "With every component nominal the run fails identically.",
    EvidenceEffect.UNUSABLE: "The run with every component nominal could not be judged.",
}


def _finding(
    hypothesis: Hypothesis,
    hypotheses: Sequence[Hypothesis],
    evidence: Sequence[Evidence],
    original_id: str,
) -> Finding:
    own = [e for e in evidence if e.hypothesis_id == hypothesis.hypothesis_id]
    repairs = [e for e in own if e.purpose is ExperimentPurpose.COMPONENT_REPAIR]
    reasons = (
        _ALL_NOMINAL_REASONS if hypothesis.kind is HypothesisKind.SCENARIO_DIFFICULTY else _REASONS
    )
    text = " ".join(reasons[e.effect] for e in repairs) or "Not tested."
    return Finding(
        hypothesis_id=hypothesis.hypothesis_id,
        status=status_of(hypothesis, hypotheses, evidence),
        tested=bool(repairs),
        run_ids=(original_id, *(e.counterfactual.run_id for e in repairs)) if repairs else (),
        explanation=text,
    )


def _needs_pairs(hypotheses: Sequence[Hypothesis], evidence: Sequence[Evidence]) -> bool:
    """Return whether pairs are worth testing.

    They are if every component was tested alone and no repair removed the failure. If the
    failure is known to remain with every component nominal, no pair can explain it.
    """
    for hypothesis in hypotheses:
        tested = any(e.hypothesis_id == hypothesis.hypothesis_id for e in evidence)
        status = status_of(hypothesis, hypotheses, evidence)
        if status is FindingStatus.SUPPORTED_CONTRIBUTING_FACTOR or (
            hypothesis.kind is HypothesisKind.COMPONENT and not tested
        ):
            return False
    return True


def _ambiguities(
    hypotheses: Sequence[Hypothesis],
    findings: Sequence[Finding],
    evidence: Sequence[Evidence],
    conclusion: Conclusion,
    config: InvestigationConfig,
) -> list[str]:
    status = {f.hypothesis_id: f.status for f in findings}
    kinds = {h.hypothesis_id: h.kind for h in hypotheses}
    notes: list[str] = []
    supported = [
        h
        for h in hypotheses
        if h.kind is HypothesisKind.COMPONENT
        and status[h.hypothesis_id] is FindingStatus.SUPPORTED_CONTRIBUTING_FACTOR
    ]
    if conclusion is Conclusion.MULTIPLE_SUPPORTED_FACTORS:
        names = ", ".join(h.components[0].value for h in supported)
        notes.append(
            f"Repairing any one of {names} removes the failure. The runs do not say which of "
            "them matters more; they may interact."
        )
    untested = [h.hypothesis_id for h, f in zip(hypotheses, findings, strict=True) if not f.tested]
    if untested:
        notes.append(f"Not tested, so nothing is known about: {', '.join(untested)}.")
    reduced = [
        e.hypothesis_id
        for e in evidence
        if e.purpose is ExperimentPurpose.COMPONENT_REPAIR
        and status[e.hypothesis_id] is FindingStatus.INCONCLUSIVE
        and e.effect is not EvidenceEffect.UNUSABLE
        and kinds[e.hypothesis_id] is not HypothesisKind.SCENARIO_DIFFICULTY
    ]
    if reduced:
        notes.append(
            f"The repairs for {', '.join(reduced)} change the run without removing the failure. "
            "Those components acted, and may contribute together with others."
        )
    difficulty = next((h for h in hypotheses if h.kind is HypothesisKind.SCENARIO_DIFFICULTY), None)
    if (
        conclusion is Conclusion.INCONCLUSIVE
        and difficulty is not None
        and status[difficulty.hypothesis_id] is FindingStatus.NOT_SUPPORTED
    ):
        notes.append(
            "Repairing every component at once removes the failure, but no smaller tested "
            "repair does. Components may interact."
            + ("" if config.test_pairs else " Pairs were not tested.")
        )
    if any(
        kinds[e.hypothesis_id] is HypothesisKind.SCENARIO_DIFFICULTY
        and e.purpose is ExperimentPurpose.COMPONENT_REPAIR
        and e.effect in (EvidenceEffect.FAILURE_REDUCED, EvidenceEffect.FAILURE_CHANGED)
        for e in evidence
    ):
        notes.append(
            "With every component nominal the scenario still fails, but differently. Part of "
            "the failure comes from the scenario and part may come from a component."
        )
    if any(
        e.purpose is ExperimentPurpose.ENVIRONMENT_CHANGE
        and e.effect is EvidenceEffect.FAILURE_REMOVED
        for e in evidence
    ):
        notes.append(
            "An easier environment also removes the failure. That shows how demanding the "
            "scenario is and supports no component."
        )
    return notes


class InvestigationSession:
    """One investigation, advanced one simulation at a time.

    Every run is made, checked and judged here, whoever chooses the order.

    Args:
        scenario: The public scenario of the original run.
        original: What is publicly known about the original run.
        simulator: Runs counterfactuals of the original run.
        config: Strategy, budget and options.
        created_at_utc: Start of the investigation, recorded in the result.

    Raises:
        NotAFailureError: If the original run did not fail.
    """

    def __init__(
        self,
        scenario: ScenarioConfig,
        original: ObservedRun,
        simulator: CounterfactualSimulator,
        config: InvestigationConfig,
        *,
        created_at_utc: datetime,
    ) -> None:
        if original.result is None or original.verdict is not Verdict.FAIL:
            raise NotAFailureError(
                f"only failed runs can be investigated; the verdict is {original.verdict.value}"
            )
        result = original.result
        if result.metadata.scenario_hash != scenario.scenario_hash():
            raise ValueError("the scenario is not the one of the original run")
        self.config = config
        self.original = summarise(result.metadata.run_id, original)
        self.hypotheses = list(
            generate_hypotheses(
                result,
                scenario.simulation.control_period_s,
                scenario_difficulty=config.test_scenario_difficulty,
            )
        )
        self.evidence: list[Evidence] = []
        self.reproduced: bool | None = None
        self._scenario = scenario
        self._skipped: list[str] = []
        self._pairs_added = False
        self._ledger = _Ledger(
            investigation_id=investigation_id(self.original, config),
            original_id=self.original.run_id,
            original=result,
            simulator=simulator,
            budget=config.max_simulations,
            created_at_utc=created_at_utc,
        )

    @property
    def simulations_used(self) -> int:
        """Simulations requested so far."""
        return self._ledger.used

    @property
    def too_many_unusable_runs(self) -> bool:
        """Whether so many runs could not be judged that testing should stop."""
        return self._ledger.unusable >= self.config.max_unusable_runs

    def reproduce(self) -> bool:
        """Run the original scenario unchanged, once, and return whether it repeated.

        Raises:
            InterventionIsolationError: If the run is not the requested one.
        """
        if self.reproduced is None:
            experiment, run = self._ledger.execute(self._scenario, ExperimentPurpose.REPRODUCTION)
            assert experiment.counterfactual_run_id is not None
            again = summarise(experiment.counterfactual_run_id, run)
            self.reproduced = (
                again.model_copy(update={"run_id": self.original.run_id}) == self.original
            )
        return self.reproduced

    def pending(self) -> list[Hypothesis]:
        """Return the hypotheses without a repair run.

        Pairs join them once every other hypothesis was tested, if they are asked for and
        worth testing.
        """
        untested = self._untested()
        if not untested and self.config.test_pairs and not self._pairs_added:
            self._pairs_added = True
            if _needs_pairs(self.hypotheses, self.evidence):
                untested = list(pair_hypotheses(tuple(self.hypotheses), len(self.hypotheses) + 1))
                self.hypotheses.extend(untested)
        return untested

    def _untested(self) -> list[Hypothesis]:
        tested = {
            e.hypothesis_id
            for e in self.evidence
            if e.purpose is ExperimentPurpose.COMPONENT_REPAIR
        }
        return [h for h in self.hypotheses if h.hypothesis_id not in tested]

    def test(self, hypothesis: Hypothesis) -> Evidence:
        """Run the repair that tests a pending hypothesis and return the evidence.

        Raises:
            ValueError: If the failure was not reproduced or the hypothesis is not pending.
            BudgetExhaustedError: If a new simulation is needed and the budget is used up.
            InterventionIsolationError: If the run differs in more than the repair.
        """
        if not self.reproduced:
            raise ValueError("nothing is tested before the original failure was reproduced")
        if hypothesis not in self._untested():
            raise ValueError(f"{hypothesis.hypothesis_id} is not an untested hypothesis")
        experiment, run = self._ledger.execute(
            self._scenario,
            ExperimentPurpose.COMPONENT_REPAIR,
            hypothesis_id=hypothesis.hypothesis_id,
            intervention=hypothesis.test_intervention(),
        )
        self.evidence.append(_evidence(experiment, self.original, self._ledger.original, run))
        return self.evidence[-1]

    def change_environment(self, change: EnvironmentChange) -> None:
        """Run an easier scenario as context; a change that does not fit is noted instead.

        Raises:
            BudgetExhaustedError: If a new simulation is needed and the budget is used up.
        """
        context = next(
            (h for h in self.hypotheses if h.kind is HypothesisKind.SCENARIO_DIFFICULTY),
            self.hypotheses[0],
        )
        try:
            easier = changed_scenario(self._scenario, change)
        except ValueError as exc:
            reason = str(exc).splitlines()[0]
            self._skipped.append(f"{change.kind.value} does not fit this scenario: {reason}.")
            return
        experiment, run = self._ledger.execute(
            easier,
            ExperimentPurpose.ENVIRONMENT_CHANGE,
            hypothesis_id=context.hypothesis_id,
            change=change,
        )
        self.evidence.append(_evidence(experiment, self.original, self._ledger.original, run))

    def findings(self) -> list[Finding]:
        """Return the status of every hypothesis that follows from the evidence so far."""
        return [
            _finding(h, self.hypotheses, self.evidence, self.original.run_id)
            for h in self.hypotheses
        ]

    def outcome(self, termination: InvestigationTermination) -> InvestigationOutcome:
        """Return the validated record of everything done so far.

        Raises:
            ValueError: If the reproduction was not run yet.
        """
        if self.reproduced is None:
            raise ValueError("an investigation starts with the reproduction")
        ledger, original_id = self._ledger, self.original.run_id
        findings = self.findings()
        conclusion = conclusion_of(self.hypotheses, findings)
        ambiguities = (
            _ambiguities(self.hypotheses, findings, self.evidence, conclusion, self.config)
            + self._skipped
        )
        if not self.reproduced:
            ambiguities.insert(0, "The original failure did not repeat bit for bit.")
        investigation = InvestigationResult(
            investigation_id=ledger.investigation_id,
            created_at_utc=ledger.created_at_utc,
            config=self.config,
            original=self.original,
            reproduced=self.reproduced,
            hypotheses=tuple(self.hypotheses),
            experiments=tuple(ledger.experiments),
            evidence=tuple(self.evidence),
            findings=tuple(findings),
            lineage=tuple(
                RunLink(
                    parent_run_id=original_id,
                    child_run_id=e.counterfactual_run_id,
                    experiment_id=e.experiment_id,
                    relation=e.purpose,
                )
                for e in ledger.experiments
                if e.counterfactual_run_id is not None and not e.reused_run
            ),
            simulations_used=ledger.used,
            termination=termination,
            conclusion=conclusion,
            ambiguities=tuple(ambiguities),
        )
        return InvestigationOutcome(investigation, dict(ledger.runs), dict(ledger.scenarios))


def investigate(
    scenario: ScenarioConfig,
    original: ObservedRun,
    simulator: CounterfactualSimulator,
    config: InvestigationConfig,
    *,
    created_at_utc: datetime,
    only: Collection[str] | None = None,
) -> InvestigationOutcome:
    """Investigate one failed run.

    Args:
        scenario: The public scenario of the original run.
        original: What is publicly known about the original run.
        simulator: Runs counterfactuals of the original run.
        config: Strategy, budget and options.
        created_at_utc: Start of the investigation, recorded in the result.
        only: Identifiers of the hypotheses to test. The others stay untested, and so
            inconclusive. All are tested if ``None``.

    Raises:
        NotAFailureError: If the original run did not fail.
        InterventionIsolationError: If a run differs from the original in more than
            what was requested.
        ValueError: If ``only`` names an unknown hypothesis.
    """
    session = InvestigationSession(
        scenario, original, simulator, config, created_at_utc=created_at_utc
    )
    if only is not None and (unknown := set(only) - {h.hypothesis_id for h in session.hypotheses}):
        raise ValueError(f"unknown hypotheses: {', '.join(sorted(unknown))}")
    termination = (
        _run_tests(session, only)
        if session.reproduce()
        else InvestigationTermination.REPRODUCTION_FAILED
    )
    return session.outcome(termination)


def _run_tests(
    session: InvestigationSession, only: Collection[str] | None = None
) -> InvestigationTermination:
    """Test hypotheses until a termination condition holds."""
    config = session.config
    strategy = make_strategy(config)
    try:
        while pending := session.pending():
            if only is not None:
                pending = [h for h in pending if h.hypothesis_id in only]
                if not pending:
                    return InvestigationTermination.STOPPED_BY_CALLER
            hypothesis = strategy.choose(pending)
            evidence = session.test(hypothesis)
            if session.too_many_unusable_runs:
                return InvestigationTermination.TOO_MANY_UNUSABLE_RUNS
            if (
                config.stop_at_first_support
                and hypothesis.components
                and evidence.effect is EvidenceEffect.FAILURE_REMOVED
            ):
                return InvestigationTermination.SUPPORT_FOUND
        for change in config.environment_changes:
            session.change_environment(change)
            if session.too_many_unusable_runs:
                return InvestigationTermination.TOO_MANY_UNUSABLE_RUNS
    except BudgetExhaustedError:
        return InvestigationTermination.BUDGET_EXHAUSTED
    return InvestigationTermination.ALL_TESTED
