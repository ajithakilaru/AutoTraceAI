"""Public schemas of a counterfactual investigation: hypotheses, evidence and findings.

The rules that turn runs into evidence, and evidence into a finding, live next to the
schemas as pure functions (:func:`effect_of`, :func:`status_of`, :func:`conclusion_of`).
The models re-apply them when they are created or loaded, so a stored status that does
not follow from its evidence is rejected.

"Supported" means a supported contributing factor in this simulator under the tested
conditions. It is never a claim of a sole root cause.
"""

from collections.abc import Sequence
from enum import StrEnum
from typing import Annotated, Final, Literal, Self

from pydantic import AwareDatetime, Field, StringConstraints, field_validator, model_validator

from autotrace_ai.schemas.base import MAX_SCENARIO_DURATION_S, RunId, Sha256Hex, StrictModel
from autotrace_ai.schemas.dataset import CounterfactualExperiment, FindingStatus
from autotrace_ai.schemas.failure import FailureMode, FailureSignature
from autotrace_ai.schemas.intervention import (
    Component,
    EnvironmentChange,
    ExperimentPurpose,
    Intervention,
)
from autotrace_ai.schemas.safety import RequirementId, Verdict
from autotrace_ai.schemas.telemetry import SimulationResult

HypothesisId = Annotated[str, StringConstraints(pattern=r"^h[0-9]{1,3}$")]

TIMING_TOLERANCE_S: Final = 0.5
"""A remaining failure must come at least this much later to count as reduced. A
project-specific research assumption."""


class HypothesisKind(StrEnum):
    """What a hypothesis claims."""

    COMPONENT = "component"
    """One component malfunctioned and contributed to the failure."""
    COMPONENT_PAIR = "component_pair"
    """Two components malfunctioned; repairing either alone is not enough."""
    SCENARIO_DIFFICULTY = "scenario_difficulty"
    """The scenario fails even with every component nominal."""


class TelemetryIndicator(StrictModel):
    """One telemetry value that raises, or does not raise, suspicion of a component."""

    name: str = Field(min_length=1, max_length=64, description="Name of the indicator.")
    value: float | None = Field(
        default=None, description="Its value in `unit`. Null if undefined in this run."
    )
    threshold: float = Field(gt=0.0, description="Level from which it is suspicious, in `unit`.")
    unit: str = Field(min_length=1, max_length=8, description="SI unit of value and threshold.")

    @property
    def suspicious(self) -> bool:
        """Whether the value reaches the threshold."""
        return self.value is not None and self.value >= self.threshold


class Hypothesis(StrictModel):
    """A candidate failure mechanism, stated before it is tested."""

    hypothesis_id: HypothesisId = Field(description="Identifier within the investigation.")
    kind: HypothesisKind = Field(description="What is claimed.")
    components: tuple[Component, ...] = Field(
        max_length=2,
        description="Suspected components, sorted. Empty for scenario_difficulty.",
    )
    statement: str = Field(
        min_length=1, max_length=300, description="The claim to test, in words. Not a result."
    )
    suspicion: float = Field(
        ge=0.0,
        le=1.0,
        description="How strongly telemetry points to it; only orders the tests, no probability.",
    )
    indicators: tuple[TelemetryIndicator, ...] = Field(
        default=(), description="Telemetry the suspicion is based on."
    )

    @model_validator(mode="after")
    def _check_components(self) -> Self:
        expected = {
            HypothesisKind.COMPONENT: 1,
            HypothesisKind.COMPONENT_PAIR: 2,
            HypothesisKind.SCENARIO_DIFFICULTY: 0,
        }[self.kind]
        if len(set(self.components)) != expected or len(self.components) != expected:
            raise ValueError(f"{self.kind.value} needs {expected} distinct component(s)")
        if list(self.components) != sorted(self.components):
            raise ValueError("components must be sorted")
        return self

    def test_intervention(self) -> Intervention:
        """Return the repair that tests this hypothesis."""
        return Intervention(restore_nominal=self.components or tuple(Component))


class ObservedRun(StrictModel):
    """Everything the blind side receives about one executed run."""

    result: SimulationResult | None = Field(
        description="Public record with telemetry. Null if the simulation failed."
    )
    verdict: Verdict = Field(description="Verdict of the safety oracle.")
    signature: FailureSignature | None = Field(
        default=None, description="Failure signature. Set exactly for the verdict fail."
    )
    error: str = Field(default="", max_length=500, description="Why there is no result, if so.")

    @model_validator(mode="after")
    def _check_parts(self) -> Self:
        if (self.signature is not None) != (self.verdict is Verdict.FAIL):
            raise ValueError("a failure signature is needed exactly for the verdict fail")
        if self.result is None and self.verdict is not Verdict.INVALID:
            raise ValueError("a run without a result is invalid")
        return self


class RunSummary(StrictModel):
    """Public outcome and telemetry figures of one run, for comparison.

    The figures come from public telemetry: distances are the *observed* ones, which a
    sensing malfunction distorts. True values stay with the safety oracle.
    """

    run_id: RunId = Field(description="The run.")
    scenario_hash: Sha256Hex | None = Field(description="Scenario run. Null without a result.")
    seed: int | None = Field(ge=0, le=2**32 - 1, description="Seed. Null without a result.")
    verdict: Verdict = Field(description="Verdict of the safety oracle.")
    failure_mode: FailureMode | None = Field(description="Most severe violation, if any.")
    violated_requirement_ids: tuple[RequirementId, ...] = Field(
        description="Violated requirements, sorted."
    )
    first_violation_time_s: float | None = Field(
        ge=0.0, le=MAX_SCENARIO_DURATION_S, description="Earliest violation, if any."
    )
    collision_time_s: float | None = Field(
        ge=0.0, le=MAX_SCENARIO_DURATION_S, description="Time of the collision, if any."
    )
    telemetry_digest: Sha256Hex | None = Field(
        description="Hash of the public telemetry. Equal hashes mean bit-identical telemetry."
    )
    min_observed_distance_m: float | None = Field(description="Smallest observed gap, if any.")
    min_perceived_ttc_s: float | None = Field(
        description="Smallest time-to-collision the controller perceived, if any."
    )
    peak_deceleration_mps2: float | None = Field(description="Largest measured deceleration.")
    final_speed_mps: float | None = Field(description="Measured ego speed at the end.")
    first_aeb_time_s: float | None = Field(
        description="When emergency braking first became active, if ever."
    )

    @model_validator(mode="after")
    def _check_outcome(self) -> Self:
        failed = self.verdict is Verdict.FAIL
        if failed != bool(self.violated_requirement_ids) or failed != (
            self.failure_mode is not None and self.first_violation_time_s is not None
        ):
            raise ValueError("violations must be given exactly for the verdict fail")
        return self


class EvidenceEffect(StrEnum):
    """What happened to the original failure in a counterfactual run."""

    FAILURE_REMOVED = "failure_removed"
    """The run passes every requirement."""
    FAILURE_REDUCED = "failure_reduced"
    """It still fails, but less severely, on fewer requirements or clearly later."""
    FAILURE_CHANGED = "failure_changed"
    """It improves in one respect and gets worse in another."""
    FAILURE_REMAINS = "failure_remains"
    """The telemetry changed, the failure did not improve."""
    NO_CHANGE = "no_change"
    """The telemetry is bit-identical: the change had no effect at all."""
    UNUSABLE = "unusable"
    """The run failed to execute or could not be judged."""


def effect_of(original: RunSummary, counterfactual: RunSummary) -> EvidenceEffect:
    """Classify what a counterfactual run did to the original failure.

    Raises:
        ValueError: If the original run did not fail.
    """
    if original.failure_mode is None or original.first_violation_time_s is None:
        raise ValueError("the original run did not fail")
    if counterfactual.verdict is Verdict.INVALID or counterfactual.telemetry_digest is None:
        return EvidenceEffect.UNUSABLE
    if counterfactual.telemetry_digest == original.telemetry_digest:
        return EvidenceEffect.NO_CHANGE
    if counterfactual.failure_mode is None or counterfactual.first_violation_time_s is None:
        return EvidenceEffect.FAILURE_REMOVED
    before = set(original.violated_requirement_ids)
    after = set(counterfactual.violated_requirement_ids)
    severity = counterfactual.failure_mode.severity_rank - original.failure_mode.severity_rank
    later_s = counterfactual.first_violation_time_s - original.first_violation_time_s
    better = bool(before - after) or severity > 0 or later_s >= TIMING_TOLERANCE_S
    worse = bool(after - before) or severity < 0
    if better:
        return EvidenceEffect.FAILURE_CHANGED if worse else EvidenceEffect.FAILURE_REDUCED
    return EvidenceEffect.FAILURE_REMAINS


class Evidence(StrictModel):
    """The comparison of one counterfactual run with the original failed run."""

    experiment_id: RunId = Field(description="Experiment that produced it.")
    hypothesis_id: HypothesisId = Field(description="Hypothesis it bears on.")
    purpose: ExperimentPurpose = Field(
        description="component_repair is a test; environment_change is context only."
    )
    original: RunSummary = Field(description="The original failed run.")
    counterfactual: RunSummary = Field(description="The counterfactual run.")
    effect: EvidenceEffect = Field(description="What happened to the original failure.")
    resolved_requirement_ids: tuple[RequirementId, ...] = Field(
        description="Violated originally, not violated now. Empty for unusable runs."
    )
    introduced_requirement_ids: tuple[RequirementId, ...] = Field(
        description="Violated now, not violated originally."
    )
    first_telemetry_difference_time_s: float | None = Field(
        ge=0.0,
        le=MAX_SCENARIO_DURATION_S,
        description="First time the public telemetry differed. Null if it never did or the "
        "run is unusable.",
    )

    @model_validator(mode="after")
    def _follows_from_the_runs(self) -> Self:
        if self.purpose is ExperimentPurpose.REPRODUCTION:
            raise ValueError("a reproduction is not evidence for or against a hypothesis")
        if self.effect is not effect_of(self.original, self.counterfactual):
            raise ValueError("the effect does not follow from the two runs")
        before = set(self.original.violated_requirement_ids)
        after = set(self.counterfactual.violated_requirement_ids)
        usable = self.effect is not EvidenceEffect.UNUSABLE
        if self.resolved_requirement_ids != (tuple(sorted(before - after)) if usable else ()):
            raise ValueError("resolved_requirement_ids does not follow from the two runs")
        if self.introduced_requirement_ids != tuple(sorted(after - before)):
            raise ValueError("introduced_requirement_ids does not follow from the two runs")
        if usable and self.purpose is ExperimentPurpose.COMPONENT_REPAIR:
            same = ("scenario_hash", "seed")
            if any(getattr(self.original, f) != getattr(self.counterfactual, f) for f in same):
                raise ValueError("a component repair must keep the scenario and the seed")
        return self


def _repair_effects(hypothesis: Hypothesis, evidence: Sequence[Evidence]) -> set[EvidenceEffect]:
    return {
        e.effect
        for e in evidence
        if e.hypothesis_id == hypothesis.hypothesis_id
        and e.purpose is ExperimentPurpose.COMPONENT_REPAIR
    }


def status_of(
    hypothesis: Hypothesis, hypotheses: Sequence[Hypothesis], evidence: Sequence[Evidence]
) -> FindingStatus:
    """Return the status of a hypothesis from all evidence of an investigation.

    Only component repairs count. Environment changes are ignored: an easier scenario
    cannot support a claim about a component.

    A repair that removes the failure supports the component. A repair without any effect
    speaks against it. A repair that changes the run while the failure stays shows that the
    component did act; it may contribute together with another one, so this is
    inconclusive, unless the scenario fails with every component nominal anyway.

    The scenario-difficulty hypothesis is tested by repairing everything, so there a
    remaining failure is the support.
    """
    effects = _repair_effects(hypothesis, evidence)
    if len(effects) != 1:
        return FindingStatus.INCONCLUSIVE  # untested, or contradictory
    effect = effects.pop()
    remains = effect in (EvidenceEffect.FAILURE_REMAINS, EvidenceEffect.NO_CHANGE)
    if hypothesis.kind is HypothesisKind.SCENARIO_DIFFICULTY:
        if remains:
            return FindingStatus.SUPPORTED_CONTRIBUTING_FACTOR
        if effect is EvidenceEffect.FAILURE_REMOVED:
            return FindingStatus.NOT_SUPPORTED
        return FindingStatus.INCONCLUSIVE
    if effect is EvidenceEffect.FAILURE_REMOVED:
        return FindingStatus.SUPPORTED_CONTRIBUTING_FACTOR
    fails_anyway = any(
        status_of(h, hypotheses, evidence) is FindingStatus.SUPPORTED_CONTRIBUTING_FACTOR
        for h in hypotheses
        if h.kind is HypothesisKind.SCENARIO_DIFFICULTY
    )
    if effect is EvidenceEffect.NO_CHANGE or (remains and fails_anyway):
        return FindingStatus.NOT_SUPPORTED
    return FindingStatus.INCONCLUSIVE


class Finding(StrictModel):
    """The status of one hypothesis after the investigation."""

    hypothesis_id: HypothesisId = Field(description="The hypothesis.")
    status: FindingStatus = Field(
        description="supported_contributing_factor, not_supported or inconclusive."
    )
    tested: bool = Field(description="Whether a component repair was run for it.")
    run_ids: tuple[RunId, ...] = Field(
        description="Runs the status is based on: the original run and the repairs."
    )
    explanation: str = Field(min_length=1, max_length=500, description="Reason in words.")


class Conclusion(StrEnum):
    """Overall outcome of an investigation. None of them claims a sole root cause."""

    ONE_SUPPORTED_FACTOR = "one_supported_factor"
    MULTIPLE_SUPPORTED_FACTORS = "multiple_supported_factors"
    """Several repairs each remove the failure: ambiguous between them."""
    JOINT_FACTORS = "joint_factors"
    """No single repair removes the failure, but repairing a pair does."""
    SCENARIO_DIFFICULTY = "scenario_difficulty"
    """The failure remains with every component nominal."""
    INCONCLUSIVE = "inconclusive"


def conclusion_of(hypotheses: Sequence[Hypothesis], findings: Sequence[Finding]) -> Conclusion:
    """Return the overall conclusion that follows from the findings."""
    kinds = {h.hypothesis_id: h.kind for h in hypotheses}
    supported = [
        kinds[f.hypothesis_id]
        for f in findings
        if f.status is FindingStatus.SUPPORTED_CONTRIBUTING_FACTOR
    ]
    singles = supported.count(HypothesisKind.COMPONENT)
    if singles:
        return (
            Conclusion.ONE_SUPPORTED_FACTOR
            if singles == 1
            else Conclusion.MULTIPLE_SUPPORTED_FACTORS
        )
    if HypothesisKind.COMPONENT_PAIR in supported:
        return Conclusion.JOINT_FACTORS
    if HypothesisKind.SCENARIO_DIFFICULTY in supported:
        return Conclusion.SCENARIO_DIFFICULTY
    return Conclusion.INCONCLUSIVE


class InvestigationStrategy(StrEnum):
    """Order in which hypotheses are tested. Both are deterministic."""

    RULE_GUIDED = "rule_guided"
    """Most suspicious component first, by fixed telemetry rules."""
    RANDOM = "random"
    """Random order from ``strategy_seed``; the baseline."""


class InvestigationConfig(StrictModel):
    """Settings of an investigation."""

    schema_version: Literal[1] = Field(default=1, description="Schema version.")
    strategy: InvestigationStrategy = Field(
        default=InvestigationStrategy.RULE_GUIDED, description="Order of the tests."
    )
    strategy_seed: int = Field(
        default=0, ge=0, le=2**32 - 1, description="Seed of the random strategy."
    )
    max_simulations: int = Field(
        default=10,
        ge=1,
        le=100,
        description="Budget: simulations the investigation may request, the reproduction included.",
    )
    test_pairs: bool = Field(
        default=False,
        description="Also repair pairs of components when no single repair removes the failure.",
    )
    test_scenario_difficulty: bool = Field(
        default=True, description="Also run the scenario with every component nominal."
    )
    environment_changes: tuple[EnvironmentChange, ...] = Field(
        default=(), max_length=10, description="Easier scenarios to run as context, if any."
    )
    stop_at_first_support: bool = Field(
        default=False,
        description="Stop once a repair removes the failure. Other factors then stay untested.",
    )
    max_unusable_runs: int = Field(
        default=2, ge=1, le=100, description="Stop after this many runs that could not be judged."
    )

    @field_validator("environment_changes")
    @classmethod
    def _unique(cls, value: tuple[EnvironmentChange, ...]) -> tuple[EnvironmentChange, ...]:
        if len(set(value)) != len(value):
            raise ValueError("environment changes must be distinct")
        return value


class InvestigationTermination(StrEnum):
    """Why an investigation stopped."""

    ALL_TESTED = "all_tested"
    BUDGET_EXHAUSTED = "budget_exhausted"
    SUPPORT_FOUND = "support_found"
    REPRODUCTION_FAILED = "reproduction_failed"
    """The original failure did not repeat bit for bit, so nothing was tested."""
    TOO_MANY_UNUSABLE_RUNS = "too_many_unusable_runs"
    STOPPED_BY_CALLER = "stopped_by_caller"
    """Whoever drove the investigation step by step stopped it with tests left."""


class RunLink(StrictModel):
    """Parent and child of a run derived from another one."""

    parent_run_id: RunId = Field(description="The original failed run.")
    child_run_id: RunId = Field(description="The run derived from it.")
    experiment_id: RunId = Field(description="Experiment that states what was changed.")
    relation: ExperimentPurpose = Field(description="Why the child was run.")


class InvestigationResult(StrictModel):
    """The complete public record of an investigation. Contains no hidden information."""

    schema_version: Literal[1] = Field(default=1, description="Schema version.")
    investigation_id: RunId = Field(
        description="Derived from the original telemetry, the scenario and the settings."
    )
    created_at_utc: AwareDatetime = Field(description="When the investigation was started.")
    config: InvestigationConfig = Field(description="Settings used.")
    original: RunSummary = Field(description="The original failed run.")
    reproduced: bool = Field(
        description="Whether the re-run gave bit-identical telemetry and the same verdict."
    )
    hypotheses: tuple[Hypothesis, ...] = Field(description="Every hypothesis considered.")
    experiments: tuple[CounterfactualExperiment, ...] = Field(
        min_length=1, description="Every simulation requested, in order; the reproduction first."
    )
    evidence: tuple[Evidence, ...] = Field(description="One entry per counterfactual run.")
    findings: tuple[Finding, ...] = Field(description="One per hypothesis, in the same order.")
    lineage: tuple[RunLink, ...] = Field(description="Parent and child of every derived run.")
    simulations_used: int = Field(ge=1, description="Simulations requested.")
    termination: InvestigationTermination = Field(description="Why it stopped.")
    conclusion: Conclusion = Field(description="Overall outcome.")
    ambiguities: tuple[str, ...] = Field(
        default=(), description="What the evidence leaves open, in words."
    )

    @model_validator(mode="after")
    def _is_consistent(self) -> Self:
        experiments = {e.experiment_id: e for e in self.experiments}
        if len(experiments) != len(self.experiments):
            raise ValueError("experiment identifiers must be unique")
        if self.experiments[0].purpose is not ExperimentPurpose.REPRODUCTION:
            raise ValueError("the first experiment must reproduce the original run")
        simulated = [e for e in self.experiments if not e.reused_run]
        if self.simulations_used != len(simulated):
            raise ValueError("simulations_used must count the runs that were not re-used")
        if self.simulations_used > self.config.max_simulations:
            raise ValueError("the budget was exceeded")
        requests = {(e.intervention, e.environment_change) for e in simulated}
        if len(requests) != len(simulated):
            raise ValueError("the same request was simulated twice")
        if any(e.original_run_id != self.original.run_id for e in self.experiments):
            raise ValueError("every experiment must refer to the original run")
        self._check_evidence(experiments)
        self._check_findings()
        children = [(link.child_run_id, link.experiment_id) for link in self.lineage]
        if children != [(e.counterfactual_run_id, e.experiment_id) for e in simulated] or any(
            link.parent_run_id != self.original.run_id for link in self.lineage
        ):
            raise ValueError("the lineage must hold every derived run once, under the original")
        return self

    def _check_evidence(self, experiments: dict[str, CounterfactualExperiment]) -> None:
        if not self.reproduced and self.evidence:
            raise ValueError("no evidence may be used when the original run was not reproduced")
        if self.reproduced and len(self.evidence) != len(self.experiments) - 1:
            raise ValueError("every counterfactual run needs its evidence")
        for item in self.evidence:
            experiment = experiments.get(item.experiment_id)
            if experiment is None:
                raise ValueError(f"evidence refers to unknown experiment {item.experiment_id}")
            if item.original != self.original:
                raise ValueError("evidence must compare with the original run")
            if (item.counterfactual.run_id, item.hypothesis_id, item.purpose) != (
                experiment.counterfactual_run_id,
                experiment.hypothesis_id,
                experiment.purpose,
            ):
                raise ValueError(f"evidence does not match experiment {item.experiment_id}")

    def _check_findings(self) -> None:
        if [f.hypothesis_id for f in self.findings] != [h.hypothesis_id for h in self.hypotheses]:
            raise ValueError("every hypothesis needs exactly one finding, in the same order")
        for hypothesis, finding in zip(self.hypotheses, self.findings, strict=True):
            own = [e for e in self.evidence if e.hypothesis_id == hypothesis.hypothesis_id]
            repairs = [e for e in own if e.purpose is ExperimentPurpose.COMPONENT_REPAIR]
            experiments = {e.experiment_id: e for e in self.experiments}
            if any(
                experiments[e.experiment_id].intervention != hypothesis.test_intervention()
                for e in repairs
            ):
                raise ValueError(f"{hypothesis.hypothesis_id} was tested by another repair")
            if finding.status is not status_of(hypothesis, self.hypotheses, self.evidence):
                raise ValueError(f"{hypothesis.hypothesis_id}: status does not follow")
            if finding.tested != bool(repairs):
                raise ValueError(f"{hypothesis.hypothesis_id}: tested does not follow")
            expected = (
                (self.original.run_id, *(e.counterfactual.run_id for e in repairs))
                if repairs
                else ()
            )
            if finding.run_ids != expected:
                raise ValueError(f"{hypothesis.hypothesis_id}: run_ids do not follow")
        if self.conclusion is not conclusion_of(self.hypotheses, self.findings):
            raise ValueError("the conclusion does not follow from the findings")

    def hypothesis(self, hypothesis_id: str) -> Hypothesis:
        """Return a hypothesis by its identifier.

        Raises:
            KeyError: If there is none.
        """
        for item in self.hypotheses:
            if item.hypothesis_id == hypothesis_id:
                return item
        raise KeyError(hypothesis_id)
