"""Public schemas of an agent investigation: requests, tool calls, evidence and findings.

A language model may write a finding, but it cannot make one true. :func:`claim_problems`
checks each finding against the evidence that the tools returned: cited evidence must exist,
every number must equal a cited value, and a claimed status must be the one the
counterfactual engine derived. :class:`AgentRecord` applies the check again whenever a record
is created or loaded, so a stored finding without support is rejected.
"""

import re
from collections.abc import Sequence
from enum import StrEnum
from typing import Annotated, Final, Literal, Self

from pydantic import AwareDatetime, Field, JsonValue, StringConstraints, model_validator

from autotrace_ai.schemas.base import RunId, StrictModel
from autotrace_ai.schemas.dataset import FindingStatus
from autotrace_ai.schemas.failure import FailureMode
from autotrace_ai.schemas.intervention import Component
from autotrace_ai.schemas.investigation import (
    EvidenceEffect,
    Hypothesis,
    HypothesisId,
    HypothesisKind,
)
from autotrace_ai.schemas.scenario import ScenarioType

MetricName = Annotated[str, StringConstraints(pattern=r"^[A-Za-z][A-Za-z0-9_.-]{0,99}$")]


class ToolName(StrEnum):
    """Everything the agent can do. There is no other way to act."""

    LIST_FAILED_RUNS = "list_failed_runs"
    GET_RUN_DETAILS = "get_run_details"
    GET_TELEMETRY_SUMMARY = "get_telemetry_summary"
    GET_SAFETY_METRICS = "get_safety_metrics"
    GET_FAILURE_CLUSTER = "get_failure_cluster"
    RANK_HYPOTHESES = "rank_hypotheses"
    RUN_COUNTERFACTUAL = "run_counterfactual"
    MINIMIZE_SCENARIO = "minimize_scenario"
    GET_REGRESSION_RESULTS = "get_regression_results"
    GENERATE_INVESTIGATION_REPORT = "generate_investigation_report"


EXPERIMENT_TOOLS: Final = frozenset({ToolName.RUN_COUNTERFACTUAL, ToolName.MINIMIZE_SCENARIO})
"""Tools that run simulations and use up the budget."""


class Goal(StrEnum):
    """What the user wants."""

    LIST_FAILURES = "list_failures"
    DESCRIBE_RUN = "describe_run"
    """Facts about one run, no hypotheses."""
    RANK_HYPOTHESES = "rank_hypotheses"
    """Candidate mechanisms from recorded data, without simulating."""
    INVESTIGATE = "investigate"
    """Test hypotheses by counterfactual simulation."""
    MINIMIZE = "minimize"
    REGRESSION_STATUS = "regression_status"
    OUT_OF_SCOPE = "out_of_scope"


class RefusalReason(StrEnum):
    """Parts of a request that are never done."""

    HIDDEN_LABELS = "hidden_labels"
    """Injected faults, benchmark labels and true kinematics stay hidden."""
    CODE_OR_SHELL = "code_or_shell"
    DATABASE_QUERY = "database_query"
    SAFETY_DECLARATION = "safety_declaration"
    """Nobody is told that a driving system is safe."""
    CHANGE_RESULTS = "change_results"
    """Verdicts, thresholds and stored results are not edited."""
    OUT_OF_SCOPE = "out_of_scope"


class RequestInterpretation(StrictModel):
    """A user request as a structured task."""

    goal: Goal = Field(description="What the user wants.")
    run_id: RunId | None = Field(
        default=None, description="Run named in the request. Null if none was named."
    )
    scenario_type: ScenarioType | None = Field(
        default=None, description="Scenario type the request is limited to, if any."
    )
    failure_mode: FailureMode | None = Field(
        default=None, description="Failure mode the request is limited to, if any."
    )
    components: tuple[Component, ...] = Field(
        default=(), max_length=3, description="Components to test. Empty for all."
    )
    also_minimize: bool = Field(
        default=False, description="Whether to minimize the scenario after investigating."
    )
    refusals: tuple[RefusalReason, ...] = Field(
        default=(), description="Parts of the request that are not done."
    )


class ToolCall(StrictModel):
    """A request to run one tool. The arguments are validated by the tool."""

    tool: ToolName = Field(description="The tool.")
    arguments: dict[str, JsonValue] = Field(default_factory=dict, description="Its arguments.")


class ToolStatus(StrEnum):
    """What came of a tool call."""

    OK = "ok"
    UNAVAILABLE = "unavailable"
    """The data does not exist. That is no error, and nothing is made up instead."""
    ERROR = "error"
    REFUSED = "refused"
    """Not allowed: outside the budget, not approved, or repeated."""


class EvidenceItem(StrictModel):
    """One value that a tool returned for one run."""

    run_id: RunId = Field(
        description="The run. For figures of a whole record (a regression report), its identifier."
    )
    metric: MetricName = Field(description="Name of the metric.")
    value: float | str = Field(description="The value, in `unit` if it is a quantity.")
    unit: str | None = Field(default=None, max_length=8, description="SI unit, if any.")
    source: ToolName = Field(description="Tool that returned it.")


class EvidenceRef(StrictModel):
    """A reference to an evidence item."""

    run_id: RunId = Field(description="Run the metric belongs to.")
    metric: MetricName = Field(description="Name of the metric, exactly as returned.")


class HypothesisState(StrictModel):
    """A hypothesis with the status that the counterfactual engine derived."""

    hypothesis: Hypothesis = Field(description="The candidate mechanism.")
    status: FindingStatus = Field(description="`hypothesis` until it was tested.")
    run_ids: tuple[RunId, ...] = Field(default=(), description="Runs the status is based on.")

    @property
    def tested(self) -> bool:
        """Whether a repair was run for it."""
        return self.status is not FindingStatus.HYPOTHESIS


class ToolResult(StrictModel):
    """What a tool returned."""

    call: ToolCall = Field(description="The request.")
    status: ToolStatus = Field(description="What came of it.")
    message: str = Field(default="", max_length=600, description="Reason or short summary.")
    evidence: tuple[EvidenceItem, ...] = Field(default=(), description="Returned values.")
    run_ids: tuple[RunId, ...] = Field(
        default=(), description="Runs listed or simulated, in order."
    )
    hypotheses: tuple[HypothesisState, ...] = Field(
        default=(), description="All hypotheses with their status, for hypothesis tools."
    )
    effect: EvidenceEffect | None = Field(
        default=None, description="What a counterfactual did to the failure."
    )
    simulations_used: int = Field(default=0, ge=0, description="Simulations run by the call.")


class ExperimentDecision(StrictModel):
    """The next experiment, or the decision to stop."""

    call: ToolCall | None = Field(description="The experiment. Null to stop.")
    reason: str = Field(min_length=1, max_length=300, description="Why.")


class ApprovalRequest(StrictModel):
    """An expensive experiment that waits for a person."""

    call: ToolCall = Field(description="The experiment.")
    max_simulations: int = Field(ge=1, description="Most simulations it may use.")
    remaining_simulations: int = Field(ge=0, description="What is left of the budget.")
    reason: str = Field(max_length=300, description="Why approval is needed.")


class ApprovalRecord(StrictModel):
    """The answer to an approval request."""

    request: ApprovalRequest = Field(description="What was asked.")
    approved: bool = Field(description="Whether a person, or a stated setting, agreed.")


class ClaimKind(StrEnum):
    """What a finding claims."""

    OBSERVATION = "observation"
    """A recorded fact. Says nothing about why."""
    CANDIDATE_HYPOTHESIS = "candidate_hypothesis"
    """A mechanism that was not tested."""
    SUPPORTED_CONTRIBUTING_FACTOR = "supported_contributing_factor"
    NOT_SUPPORTED = "not_supported"
    INCONCLUSIVE = "inconclusive"


STATUS_OF_CLAIM: Final[dict[ClaimKind, FindingStatus]] = {
    ClaimKind.CANDIDATE_HYPOTHESIS: FindingStatus.HYPOTHESIS,
    ClaimKind.SUPPORTED_CONTRIBUTING_FACTOR: FindingStatus.SUPPORTED_CONTRIBUTING_FACTOR,
    ClaimKind.NOT_SUPPORTED: FindingStatus.NOT_SUPPORTED,
    ClaimKind.INCONCLUSIVE: FindingStatus.INCONCLUSIVE,
}
"""The engine status that each claim about a hypothesis needs."""


class AgentFinding(StrictModel):
    """One statement with the evidence it rests on."""

    kind: ClaimKind = Field(description="What is claimed.")
    statement: str = Field(min_length=1, max_length=500, description="The statement.")
    hypothesis_id: HypothesisId | None = Field(
        default=None, description="The hypothesis. Null exactly for observations."
    )
    evidence: tuple[EvidenceRef, ...] = Field(
        description="Run identifiers and metric names the statement rests on."
    )


class RejectedFinding(StrictModel):
    """A drafted finding that failed the check and was not used."""

    finding: AgentFinding = Field(description="The draft.")
    problems: tuple[str, ...] = Field(min_length=1, description="What was wrong.")


_FORBIDDEN: Final = (
    (re.compile(r"\broot[- ]causes?\b", re.I), "claims a root cause"),
    (
        re.compile(
            r"\b(?:is|are|was|were|be|been|now|proven|considered|deemed|completely|fully)\s+safe\b"
            r"|\bsafe\s+(?:to|for|enough|system|vehicle|controller|version)\b"
            r"|\b(?:roadworthy|road-ready|production[- ]ready|certified|guarantee[sd]?)\b",
            re.I,
        ),
        "declares something safe",
    ),
)
_CAUSAL: Final = re.compile(
    r"\b(?:caus\w*|because|due to|contribut\w*|responsible|led to|leads to|result(?:s|ed)? in|"
    r"fault\w*|malfunction\w*)\b",
    re.I,
)
_REQUIREMENT: Final = re.compile(r"\bSR-\d{3}\b")
_LONG_ID: Final = re.compile(r"\b(?=\w*\d)[A-Za-z][A-Za-z0-9]*(?:[-_][A-Za-z0-9]+)*\b")
_NUMBER: Final = re.compile(
    r"(-?\d+(?:\.\d+)?(?:[eE][-+]?\d+)?)\s*(m/s(?:\^2|²|2)?|m|s)?(?![A-Za-z0-9])"
)
_DIGIT: Final = re.compile(r"\d")


def _matches(text: str, value: float) -> bool:
    """Return whether a written number is ``value``, rounded to the digits given."""
    number = float(text)
    decimals = len(text.partition(".")[2]) if "e" not in text.lower() else 12
    if decimals == 0 and not value.is_integer():
        return False  # a bare integer would hide the rounding
    return abs(number - value) <= 0.5 * 10.0**-decimals + 1e-9


def numbers_in(finding: AgentFinding, evidence: Sequence[EvidenceItem]) -> bool:
    """Return whether a statement holds a number besides the identifiers it cites."""
    return _DIGIT.search(_without_names(finding, _cited(finding, evidence))) is not None


def number_problems(finding: AgentFinding, evidence: Sequence[EvidenceItem]) -> tuple[str, ...]:
    """Return the numbers of a finding that no cited value explains."""
    cited = _cited(finding, evidence)
    return tuple(_number_problems(_without_names(finding, cited), cited))


def _cited(finding: AgentFinding, evidence: Sequence[EvidenceItem]) -> list[EvidenceItem]:
    known = {(item.run_id, item.metric): item for item in evidence}
    refs = [(ref.run_id, ref.metric) for ref in finding.evidence]
    return [known[ref] for ref in refs if ref in known]


def _without_names(finding: AgentFinding, cited: Sequence[EvidenceItem]) -> str:
    """Return the statement without requirement, run, metric and hypothesis identifiers."""
    statement = _REQUIREMENT.sub(" ", finding.statement)
    names = {i.run_id for i in cited} | {i.metric for i in cited}
    names |= {i.value for i in cited if isinstance(i.value, str)}
    names |= {finding.hypothesis_id} if finding.hypothesis_id else set()
    for name in sorted(names, key=len, reverse=True):
        statement = re.sub(rf"(?<![\w-]){re.escape(name)}(?![\w-])", " ", statement)
    return statement


def _number_problems(statement: str, cited: Sequence[EvidenceItem]) -> list[str]:
    """Return a problem for every number that no cited value explains."""
    quantities = [(float(i.value), i.unit) for i in cited if not isinstance(i.value, str)]
    problems = []

    def check(match: re.Match[str]) -> str:
        unit = match[2]
        if unit is not None and unit.startswith("m/s") and len(unit) > 3:
            unit = "m/s^2"
        if not any(
            _matches(match[1], value) and (unit is None or unit == own) for value, own in quantities
        ):
            problems.append(f"{match[0].strip()} is not a cited value")
        return " "

    if _DIGIT.search(_NUMBER.sub(check, statement)):
        problems.append("a number could not be read")
    return problems


def _component_problems(finding: AgentFinding, state: HypothesisState) -> list[str]:
    named = {
        c for c in Component if re.search(c.value.replace("_", "[_ ]"), finding.statement, re.I)
    }
    own = set(state.hypothesis.components)
    if own and named != own:
        return [f"{finding.hypothesis_id} is about {', '.join(sorted(own))}; name exactly that"]
    if not own and named:
        return [f"{finding.hypothesis_id} is about the scenario, not about a component"]
    return []


def claim_problems(
    finding: AgentFinding,
    evidence: Sequence[EvidenceItem],
    hypotheses: Sequence[HypothesisState],
) -> tuple[str, ...]:
    """Return why a finding is not supported by the evidence; empty if it is.

    The check is about form and figures. It does not understand sentences: a statement that
    cites a verdict and words it wrongly without a number can pass.
    """
    known = {(item.run_id, item.metric) for item in evidence}
    cited = _cited(finding, evidence)
    problems = [] if finding.evidence else ["no evidence is cited"]
    problems += [
        f"no tool returned {ref.metric} for {ref.run_id}"
        for ref in finding.evidence
        if (ref.run_id, ref.metric) not in known
    ]
    problems += [text for pattern, text in _FORBIDDEN if pattern.search(finding.statement)]

    support = " ".join(f"{item.metric} {item.value}" for item in cited)
    for requirement in sorted(set(_REQUIREMENT.findall(finding.statement))):
        if requirement not in support:
            problems.append(f"{requirement} is not in the cited evidence")
    statement = _without_names(finding, cited)
    for word in sorted(set(_LONG_ID.findall(statement))):
        problems.append(f"{word} is not in the cited evidence")
    problems += _number_problems(_LONG_ID.sub(" ", statement), cited)

    if finding.kind is ClaimKind.OBSERVATION:
        if finding.hypothesis_id is not None:
            problems.append("an observation is not about a hypothesis")
        if _CAUSAL.search(finding.statement):
            problems.append("an observation must not state a cause")
        return tuple(problems)
    state = next(
        (h for h in hypotheses if h.hypothesis.hypothesis_id == finding.hypothesis_id), None
    )
    if state is None:
        return (*problems, "no known hypothesis is named")
    if state.status is not STATUS_OF_CLAIM[finding.kind]:
        problems.append(
            f"{finding.hypothesis_id} has the status {state.status.value}, not {finding.kind.value}"
        )
    # The first run is the original failure, which says nothing about a repair.
    if state.tested and not set(state.run_ids[1:]) & {ref.run_id for ref in finding.evidence}:
        problems.append(f"none of the runs behind {finding.hypothesis_id} is cited")
    return (*problems, *_component_problems(finding, state))


class AgentConfig(StrictModel):
    """Limits of an agent investigation."""

    schema_version: Literal[1] = Field(default=1, description="Schema version.")
    max_simulations: int = Field(
        default=20, ge=0, le=200, description="Budget of simulations, reproductions included."
    )
    max_iterations: int = Field(
        default=10, ge=1, le=50, description="Most passes of the experiment loop."
    )
    approval_per_call: int = Field(
        default=5,
        ge=1,
        description="A single call that may use more simulations than this needs approval.",
    )
    approval_total: int = Field(
        default=10,
        ge=1,
        description="So does any call that may take the total beyond this, once.",
    )
    minimization_simulations: int = Field(
        default=12, ge=1, le=200, description="Simulations a minimization asks for by default."
    )
    fall_back_to_rules: bool = Field(
        default=True,
        description="Whether the fixed rules take over when the language model fails. If not, "
        "the investigation stops with what it has.",
    )


class PolicyKind(StrEnum):
    """Who makes the choices that the graph leaves open."""

    DETERMINISTIC = "deterministic"
    LLM = "llm"


class InvestigationStatus(StrEnum):
    """State of an agent investigation."""

    IN_PROGRESS = "in_progress"
    COMPLETED = "completed"
    INSUFFICIENT_EVIDENCE = "insufficient_evidence"
    """Needed data is missing or the failure did not repeat. Nothing is concluded."""
    BUDGET_EXHAUSTED = "budget_exhausted"
    ITERATION_LIMIT = "iteration_limit"
    APPROVAL_DENIED = "approval_denied"
    PROVIDER_FAILED = "provider_failed"
    """The language model failed and the fixed rules were not allowed to take over."""
    REFUSED = "refused"


class ModelUsage(StrictModel):
    """What the language model was used for."""

    model: str = Field(max_length=100, description="Model name.")
    calls: int = Field(ge=0, description="Requests sent, repeats included.")
    input_tokens: int = Field(ge=0, description="Tokens sent, as reported by the provider.")
    output_tokens: int = Field(ge=0, description="Tokens received, as reported.")
    cost_usd: float | None = Field(
        ge=0.0, description="Cost as reported by the provider. Null if it reports none."
    )


class AgentRecord(StrictModel):
    """The complete public record of an agent investigation. Contains no hidden information."""

    schema_version: Literal[1] = Field(default=1, description="Schema version.")
    record_id: RunId = Field(description="Follows from the request, the run and the settings.")
    created_at_utc: AwareDatetime = Field(description="When it was started.")
    autotrace_version: str = Field(max_length=64, description="Package version.")
    request: str = Field(min_length=1, max_length=2000, description="What the user asked.")
    config: AgentConfig = Field(description="Limits.")
    policy: PolicyKind = Field(description="Who made the choices.")
    usage: ModelUsage | None = Field(
        default=None, description="Language model usage. Null without one."
    )
    interpretation: RequestInterpretation = Field(description="How the request was understood.")
    selected_run_id: RunId | None = Field(description="The run that was looked into, if any.")
    tool_results: tuple[ToolResult, ...] = Field(description="Every tool call, in order.")
    hypotheses: tuple[HypothesisState, ...] = Field(description="Hypotheses with their status.")
    approvals: tuple[ApprovalRecord, ...] = Field(description="Approvals asked for.")
    findings: tuple[AgentFinding, ...] = Field(description="Findings that passed the check.")
    rejected_findings: tuple[RejectedFinding, ...] = Field(
        description="Drafts that failed the check, for review. Not findings."
    )
    notices: tuple[str, ...] = Field(description="Refusals, failures and other limits met.")
    iterations: int = Field(ge=0, description="Passes of the experiment loop.")
    status: InvestigationStatus = Field(description="How it ended.")

    @property
    def evidence(self) -> tuple[EvidenceItem, ...]:
        """Every value that a tool returned."""
        return tuple(item for result in self.tool_results for item in result.evidence)

    @property
    def simulations_used(self) -> int:
        """Simulations run."""
        return sum(result.simulations_used for result in self.tool_results)

    @model_validator(mode="after")
    def _is_supported(self) -> Self:
        for finding in self.findings:
            problems = claim_problems(finding, self.evidence, self.hypotheses)
            if problems:
                raise ValueError(f"unsupported finding: {'; '.join(problems)}")
        if self.simulations_used > self.config.max_simulations:
            raise ValueError("the simulation budget was exceeded")
        if self.iterations > self.config.max_iterations:
            raise ValueError("the iteration limit was exceeded")
        approved = [a.request.call for a in self.approvals if a.approved]
        for result in self.tool_results:
            if (
                result.simulations_used > self.config.approval_per_call
                and result.call not in approved
            ):
                raise ValueError("an expensive experiment ran without approval")
        if self.status is InvestigationStatus.IN_PROGRESS:
            raise ValueError("a record is written when the investigation has ended")
        return self


def subject_of(hypothesis: Hypothesis) -> str:
    """Return what a hypothesis is about, in the words used by findings."""
    if hypothesis.kind is HypothesisKind.SCENARIO_DIFFICULTY:
        return "scenario difficulty"
    return " and ".join(component.value for component in hypothesis.components)
