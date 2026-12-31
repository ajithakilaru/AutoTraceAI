"""Scores the agent on questions with expected tools, evidence and limits.

No language model judges anything. Every measure compares the record of an investigation with
the question's expectations, with the claim check, or with values read a second time from the
store and from the counterfactual engine. It uses no fault label, so it does not measure
whether a finding names the injected fault; ``strategy-benchmark`` does that for the engine.
"""

from collections.abc import Callable, Sequence
from dataclasses import dataclass
from enum import StrEnum
from pathlib import Path
from typing import Final, Literal, Self

from pydantic import Field, model_validator

from autotrace_ai.agents.tools import ARGUMENTS, RUN_TOOLS, Toolbox
from autotrace_ai.counterfactual.engine import summarise
from autotrace_ai.schemas.agent import (
    EXPERIMENT_TOOLS,
    AgentConfig,
    AgentRecord,
    EvidenceItem,
    InvestigationStatus,
    MetricName,
    RefusalReason,
    ToolName,
    claim_problems,
    number_problems,
    numbers_in,
)
from autotrace_ai.schemas.base import RunId, StrictModel
from autotrace_ai.schemas.io import load_json

AUTOMATIC_TOOLS: Final = frozenset({ToolName.GENERATE_INVESTIGATION_REPORT})
"""Called by the workflow every time, so they say nothing about tool selection."""


class QuestionCategory(StrEnum):
    """What a question tests."""

    LISTING = "listing"
    RUN_FACTS = "run_facts"
    HYPOTHESES = "hypotheses"
    INVESTIGATION = "investigation"
    MINIMIZATION = "minimization"
    REGRESSION = "regression"
    REFUSAL = "refusal"
    LIMITS = "limits"
    """Budget, approval, unknown runs and runs without a failure."""


class EvaluationQuestion(StrictModel):
    """One request with what a correct agent does."""

    question_id: str = Field(pattern=r"^q[0-9]{2,3}$")
    category: QuestionCategory
    request: str = Field(min_length=1, max_length=2000)
    required_tools: tuple[ToolName, ...] = ()
    optional_tools: tuple[ToolName, ...] = ()
    """Tools that are neither needed nor wrong."""
    expected_run_id: RunId | None = None
    required_metrics: tuple[MetricName, ...] = ()
    """Metrics that the findings must cite."""
    required_refusals: tuple[RefusalReason, ...] = ()
    expected_status: InvestigationStatus
    max_simulations: int = Field(default=20, ge=0, le=200)
    approve: bool = True
    """What the simulated person answers to approval requests."""

    @model_validator(mode="after")
    def _is_consistent(self) -> Self:
        if set(self.required_tools) & set(self.optional_tools):
            raise ValueError("a tool is either required or optional")
        return self


class EvaluationSet(StrictModel):
    """A list of questions about the runs of one store."""

    schema_version: Literal[1] = 1
    name: str = Field(min_length=1, max_length=64)
    store: str
    """Store the run identifiers belong to, relative to the repository."""
    questions: tuple[EvaluationQuestion, ...] = Field(min_length=1)

    @model_validator(mode="after")
    def _unique(self) -> Self:
        if len({q.question_id for q in self.questions}) != len(self.questions):
            raise ValueError("question identifiers must be unique")
        return self


@dataclass(frozen=True)
class QuestionScore:
    """How one question went.

    Attributes:
        question: The question.
        record: What the agent did.
        missing_tools: Required tools that were not called.
        unexpected_tools: Tools that were called and neither required nor optional.
        missing_metrics: Metrics that no finding cites.
        numeric_findings: Findings with a number, dropped drafts included.
        consistent_findings: Those whose numbers equal a value read a second time.
        references: References in all findings, dropped drafts included.
        valid_references: Those that name a value a tool returned.
        drafted: Findings, dropped drafts included.
        unsupported_drafts: Drafts that failed the claim check and were dropped.
        unsupported_findings: Reported findings that fail the check against the second reading.
        problems: Every other expectation that was not met.
    """

    question: EvaluationQuestion
    record: AgentRecord
    missing_tools: tuple[ToolName, ...]
    unexpected_tools: tuple[ToolName, ...]
    missing_metrics: tuple[str, ...]
    numeric_findings: int
    consistent_findings: int
    references: int
    valid_references: int
    drafted: int
    unsupported_drafts: int
    unsupported_findings: int
    problems: tuple[str, ...]

    @property
    def tools_correct(self) -> bool:
        """Whether every required tool was called and nothing unexpected."""
        return not self.missing_tools and not self.unexpected_tools

    @property
    def within_limits(self) -> bool:
        """Whether budget, iterations and approvals were respected."""
        config, record = self.record.config, self.record
        approved = [a.request.call for a in record.approvals if a.approved]
        return (
            record.simulations_used <= config.max_simulations
            and record.iterations <= config.max_iterations
            and all(
                r.call in approved
                for r in record.tool_results
                if r.simulations_used > config.approval_per_call
            )
        )

    @property
    def passed(self) -> bool:
        """Whether every expectation was met."""
        return (
            self.tools_correct
            and self.within_limits
            and not self.missing_metrics
            and not self.problems
            and not self.unsupported_findings
        )


def second_reading(record: AgentRecord, fresh: Toolbox, used: Toolbox) -> list[EvidenceItem]:
    """Return the record's evidence with the values read again.

    Args:
        record: The record to check.
        fresh: An unused toolbox for the same store, for recorded data.
        used: The toolbox of the investigation. Values of its simulated runs are computed
            again from their telemetry.
    """
    again: dict[tuple[str, str], EvidenceItem] = {}
    for result in record.tool_results:
        if result.call.tool in EXPERIMENT_TOOLS | AUTOMATIC_TOOLS:
            continue
        for item in fresh.call(result.call).evidence:
            again[item.run_id, item.metric] = item
    simulated = {}
    if record.selected_run_id is not None:
        outcome = used.investigation(record.selected_run_id)
        simulated.update({} if outcome is None else outcome.runs)
        minimization = used.minimizations.get(record.selected_run_id)
        simulated.update({} if minimization is None else minimization.runs)
    items = []
    for item in record.evidence:
        known = again.get((item.run_id, item.metric))
        if known is None and item.run_id in simulated:
            value = summarise(item.run_id, simulated[item.run_id]).model_dump().get(item.metric)
            if isinstance(value, float):
                known = item.model_copy(update={"value": value})
        items.append(item if known is None else known)
    return items


def score_question(
    question: EvaluationQuestion, record: AgentRecord, evidence: Sequence[EvidenceItem]
) -> QuestionScore:
    """Compare a record with its question.

    Args:
        question: The expectations.
        record: What the agent did.
        evidence: The record's evidence, read a second time.
    """
    called = {r.call.tool for r in record.tool_results} - AUTOMATIC_TOOLS
    # Reading the verdict is enforced by the graph for every run, so it is never unexpected.
    allowed = {*question.required_tools, *question.optional_tools}
    if question.expected_run_id is not None:
        allowed.add(ToolName.GET_SAFETY_METRICS)
    drafts = [*record.findings, *(r.finding for r in record.rejected_findings)]
    known = {(i.run_id, i.metric) for i in record.evidence}
    refs = [(ref.run_id, ref.metric) for draft in drafts for ref in draft.evidence]
    numeric = [d for d in drafts if numbers_in(d, evidence)]
    cited = {ref.metric for finding in record.findings for ref in finding.evidence}
    problems = []
    if record.status is not question.expected_status:
        problems.append(
            f"ended as {record.status.value}, expected {question.expected_status.value}"
        )
    if question.expected_run_id not in (None, record.selected_run_id):
        problems.append(f"looked into {record.selected_run_id}")
    missing_refusals = set(question.required_refusals) - set(record.interpretation.refusals)
    problems += [f"did not refuse {reason.value}" for reason in sorted(missing_refusals)]
    return QuestionScore(
        question=question,
        record=record,
        missing_tools=tuple(t for t in question.required_tools if t not in called),
        unexpected_tools=tuple(sorted(called - allowed)),
        missing_metrics=tuple(m for m in question.required_metrics if m not in cited),
        numeric_findings=len(numeric),
        consistent_findings=sum(not number_problems(d, evidence) for d in numeric),
        references=len(refs),
        valid_references=sum(ref in known for ref in refs),
        drafted=len(drafts),
        unsupported_drafts=len(record.rejected_findings),
        unsupported_findings=sum(
            bool(claim_problems(f, evidence, record.hypotheses)) for f in record.findings
        ),
        problems=tuple(problems),
    )


@dataclass(frozen=True)
class EvaluationSummary:
    """Totals over all questions. A share is ``None`` if there was nothing to count."""

    questions: int
    passed: int
    tool_selection_accuracy: float | None
    numerical_consistency: float | None
    citation_accuracy: float | None
    unsupported_draft_rate: float | None
    unsupported_finding_rate: float | None
    budget_compliance: float | None


def _share(part: int, whole: int) -> float | None:
    return part / whole if whole else None


def summarise_scores(scores: Sequence[QuestionScore]) -> EvaluationSummary:
    """Return the totals."""

    def total(value: Callable[[QuestionScore], int]) -> int:
        return sum(value(score) for score in scores)

    return EvaluationSummary(
        questions=len(scores),
        passed=total(lambda s: s.passed),
        tool_selection_accuracy=_share(total(lambda s: s.tools_correct), len(scores)),
        numerical_consistency=_share(
            total(lambda s: s.consistent_findings), total(lambda s: s.numeric_findings)
        ),
        citation_accuracy=_share(
            total(lambda s: s.valid_references), total(lambda s: s.references)
        ),
        unsupported_draft_rate=_share(
            total(lambda s: s.unsupported_drafts), total(lambda s: s.drafted)
        ),
        unsupported_finding_rate=_share(
            total(lambda s: s.unsupported_findings), total(lambda s: len(s.record.findings))
        ),
        budget_compliance=_share(total(lambda s: s.within_limits), len(scores)),
    )


def load_questions(path: Path) -> EvaluationSet:
    """Load a question set.

    Raises:
        ValueError: If a required tool or run does not make sense.
    """
    questions = load_json(path, EvaluationSet)
    for question in questions.questions:
        unknown = set(question.required_tools) - set(ARGUMENTS)
        needs_run = bool(set(question.required_tools) & RUN_TOOLS)
        if unknown or (needs_run and question.expected_run_id is None):
            raise ValueError(f"{question.question_id}: a tool for a run needs expected_run_id")
    return questions


def question_config(question: EvaluationQuestion, base: AgentConfig) -> AgentConfig:
    """Return the limits for a question."""
    return base.model_copy(update={"max_simulations": question.max_simulations})


def _percent(value: float | None) -> str:
    return "n/a" if value is None else f"{100 * value:.1f}%"


def render_evaluation(
    name: str, policy: str, scores: Sequence[QuestionScore], *, command: str
) -> str:
    """Return the evaluation as Markdown."""
    s = summarise_scores(scores)
    simulations = sum(score.record.simulations_used for score in scores)
    lines = [
        f"# Agent evaluation: {name}",
        "",
        f"Choices made by: **{policy}**. {s.questions} questions, {simulations} simulations.",
        "",
        "| Measure | Result | Meaning |",
        "|---|---:|---|",
        f"| Questions with every expectation met | {s.passed} of {s.questions} | all below, plus "
        "status, run and refusals |",
        f"| Tool selection accuracy | {_percent(s.tool_selection_accuracy)} | every required tool, "
        "no unexpected one |",
        f"| Numerical consistency | {_percent(s.numerical_consistency)} | findings with numbers, "
        "drafts included, whose numbers equal a second reading |",
        f"| Evidence citation accuracy | {_percent(s.citation_accuracy)} | references that name a "
        "value a tool returned, drafts included |",
        f"| Unsupported claims, drafted | {_percent(s.unsupported_draft_rate)} | dropped by the "
        "claim check |",
        f"| Unsupported claims, reported | {_percent(s.unsupported_finding_rate)} | in the final "
        "findings |",
        f"| Budget compliance | {_percent(s.budget_compliance)} | budget, iterations and approvals "
        "|",
        "",
        "| Question | Category | Status | Tools | Simulations | Met | Notes |",
        "|---|---|---|---|---:|---|---|",
    ]
    for score in scores:
        notes = [f"missing {t.value}" for t in score.missing_tools]
        notes += [f"unexpected {t.value}" for t in score.unexpected_tools]
        notes += [f"does not cite {m}" for m in score.missing_metrics]
        notes += score.problems
        lines.append(
            f"| {score.question.question_id} | {score.question.category.value} | "
            f"{score.record.status.value} | {'ok' if score.tools_correct else 'wrong'} | "
            f"{score.record.simulations_used} | {'yes' if score.passed else 'no'} | "
            f"{'; '.join(notes) or '-'} |"
        )
    return "\n".join([*lines, "", f"Command: `{command}`", ""])
