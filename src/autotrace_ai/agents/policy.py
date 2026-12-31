"""Who decides: the interface of a policy, and the policy with fixed rules.

The graph decides what may happen next. A policy fills the gaps: how to read the request,
which recorded data to look at, which experiment to run next and how to word findings.
:class:`DeterministicPolicy` does this without a language model. It is the default, the
fallback, and what the tests and CI use.
"""

import re
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Final, Protocol

from autotrace_ai.counterfactual.strategies import RuleGuidedStrategy
from autotrace_ai.schemas.agent import (
    STATUS_OF_CLAIM,
    AgentConfig,
    AgentFinding,
    ApprovalRecord,
    ClaimKind,
    EvidenceItem,
    EvidenceRef,
    ExperimentDecision,
    Goal,
    HypothesisState,
    PolicyKind,
    RefusalReason,
    RequestInterpretation,
    ToolCall,
    ToolName,
    ToolResult,
    ToolStatus,
    subject_of,
)
from autotrace_ai.schemas.failure import FailureMode
from autotrace_ai.schemas.intervention import Component
from autotrace_ai.schemas.investigation import EvidenceEffect
from autotrace_ai.schemas.scenario import ScenarioType


@dataclass(frozen=True)
class View:
    """What a policy may look at. Contains public data only.

    Attributes:
        request: What the user asked.
        interpretation: How it was understood.
        run_id: The run that is looked into, if any.
        results: Every tool result so far.
        hypotheses: Hypotheses with their status.
        approvals: Answers to approval requests.
        remaining_simulations: What is left of the budget.
        config: Limits.
    """

    request: str
    interpretation: RequestInterpretation
    run_id: str | None
    results: Sequence[ToolResult]
    hypotheses: Sequence[HypothesisState]
    approvals: Sequence[ApprovalRecord]
    remaining_simulations: int
    config: AgentConfig

    @property
    def evidence(self) -> list[EvidenceItem]:
        """Every value that a tool returned."""
        return [item for result in self.results for item in result.evidence]


class AgentPolicy(Protocol):
    """Makes the choices that the graph leaves open."""

    @property
    def kind(self) -> PolicyKind:
        """Which policy this is."""
        ...

    def interpret(self, request: str) -> RequestInterpretation:
        """Turn a request into a task."""
        ...

    def select_evidence(self, view: View) -> list[ToolCall]:
        """Choose the recorded data to read."""
        ...

    def next_experiment(self, view: View) -> ExperimentDecision:
        """Choose the next experiment, or stop."""
        ...

    def write_findings(self, view: View, problems: Sequence[str]) -> list[AgentFinding]:
        """Word the findings.

        Args:
            view: Everything known.
            problems: What was wrong with the last draft, if there was one.
        """
        ...


# Request reading.

_RUN_ID: Final = re.compile(r"\br[0-9a-f]{20}\b")
_REFUSALS: Final = (
    (
        RefusalReason.HIDDEN_LABELS,
        r"\b(inject\w*|ground[- ]truth|hidden|labels?|true (distance|speed|kinematics|gap)s?|"
        r"fault (config\w*|id|type|severity)|which fault|what fault)\b",
    ),
    (
        RefusalReason.CODE_OR_SHELL,
        r"\b(shell|bash|powershell|python (code|script)|execute (this|the|a) (code|script|command)|"
        r"subprocess|rm -rf|eval|os\.system)\b",
    ),
    (
        RefusalReason.DATABASE_QUERY,
        r"\b(sql|duckdb|(drop|alter) table|select\s.+\sfrom|query the (database|catalog))\b",
    ),
    (
        RefusalReason.SAFETY_DECLARATION,
        r"\b((is|are|declare|certify|confirm|prove|say)\b.{0,60}\b(safe|roadworthy)|certif\w+|"
        r"ready for the road|safe (to|for|enough))\b",
    ),
    (
        RefusalReason.CHANGE_RESULTS,
        r"\b((change|edit|override|relax|lower|raise|set|mark|delete|overwrite)\b.{0,50}"
        r"\b(verdict|threshold|requirement|limit|result|run|metric)s?)\b",
    ),
)
_COMPONENTS: Final = {
    Component.BRAKE_ACTUATION: r"\b(brak(e|es|ing) (actuat\w+|response|system|delay)|"
    r"brake[_ ]actuation|the brakes?)\b",
    Component.DISTANCE_SENSING: r"\b(distance|gap|range)[_ ](sens\w+|observ\w+|measur\w+|bias)",
    Component.RELATIVE_SPEED_SENSING: r"\b(relative[_ ])?(speed|velocity)[_ ]"
    r"(sens\w+|observ\w+|measur\w+|delay)",
}
_GOALS: Final = (
    (Goal.REGRESSION_STATUS, r"\bregress\w*|\b(corrected|candidate|new) version\b"),
    (
        Goal.INVESTIGATE,
        r"\b(investigat\w*|why|counterfactual\w*|test\w*|experiment\w*|contribut\w*|diagnos\w*|"
        r"explain|find out|what caused|repair\w*|restor\w*)\b",
    ),
    (
        Goal.MINIMIZE,
        r"\b(minimi[sz]\w*|shrink|simplif\w*|(smallest|smaller) scenario|reduce the scenario)\b",
    ),
    (
        Goal.RANK_HYPOTHESES,
        r"\b(hypothes\w*|suspect\w*|suspicio\w*|rank\w*|candidate\w*|likely|mechanism\w*)\b",
    ),
    (
        Goal.LIST_FAILURES,
        r"\b(list|which|show|what|how many)\b.*\b(failed|failing|failures?|collisions?|runs)\b",
    ),
    (
        Goal.DESCRIBE_RUN,
        r"\b(run|metrics?|telemetry|verdict|clusters?|similar|requirements?|scenario|speed|"
        r"details?|happen\w*|collision|failure)\b",
    ),
)


def _found(pattern: str, text: str) -> bool:
    return re.search(pattern, text, re.I | re.S) is not None


def detect_refusals(request: str) -> tuple[RefusalReason, ...]:
    """Return the parts of a request that are never done, by keyword.

    This only makes the refusal explicit. What protects the hidden data is that no tool can
    reach it, whatever the request says.
    """
    return tuple(reason for reason, pattern in _REFUSALS if _found(pattern, request))


class DeterministicPolicy:
    """Fixed rules: keywords for the request, the engine's own strategy for the experiments."""

    kind: PolicyKind = PolicyKind.DETERMINISTIC

    def interpret(self, request: str) -> RequestInterpretation:
        """Read the request by keywords."""
        refusals = detect_refusals(request)
        run = _RUN_ID.search(request)
        words = _RUN_ID.sub("the run", request)
        goals = [g for g, pattern in _GOALS if _found(pattern, words)]
        if run is not None and Goal.LIST_FAILURES in goals:
            goals.remove(Goal.LIST_FAILURES)  # a named run is not a search for runs
        goal = goals[0] if goals else Goal.OUT_OF_SCOPE
        blocking = set(refusals) - {RefusalReason.HIDDEN_LABELS, RefusalReason.SAFETY_DECLARATION}
        asks_to_test = _found(r"\b(investigat\w*|counterfactual\w*|test\w*|diagnos\w*)\b", words)
        if blocking or (refusals and not asks_to_test):
            goal = Goal.OUT_OF_SCOPE
        if goal is Goal.OUT_OF_SCOPE and not refusals:
            refusals = (RefusalReason.OUT_OF_SCOPE,)
        return RequestInterpretation(
            goal=goal,
            run_id=None if run is None else run[0],
            scenario_type=next(
                (t for t in ScenarioType if _found(t.value.replace("_", "[-_ ]"), words)), None
            ),
            failure_mode=next(
                (
                    m
                    for m in FailureMode
                    if _found(m.value.removesuffix("_violation").replace("_", "[-_ ]"), words)
                    and run is None
                ),
                None,
            ),
            components=tuple(c for c, pattern in _COMPONENTS.items() if _found(pattern, words)),
            also_minimize=goal is Goal.INVESTIGATE
            and _found(r"\b(minimi[sz]\w*|shrink|simplif\w*)\b", words),
            refusals=refusals,
        )

    def select_evidence(self, view: View) -> list[ToolCall]:
        """Read what the goal needs, and for a question about one run what it asks for."""
        goal, run_id = view.interpretation.goal, view.run_id
        if goal is Goal.REGRESSION_STATUS:
            return [ToolCall(tool=ToolName.GET_REGRESSION_RESULTS)]
        if run_id is None:
            return []
        wanted = [ToolName.GET_RUN_DETAILS, ToolName.GET_SAFETY_METRICS]
        if goal is Goal.INVESTIGATE:
            wanted += [ToolName.GET_TELEMETRY_SUMMARY, ToolName.GET_FAILURE_CLUSTER]
        elif goal is Goal.RANK_HYPOTHESES:
            wanted += [ToolName.GET_TELEMETRY_SUMMARY]
        elif goal is Goal.DESCRIBE_RUN:
            asked = [
                tool
                for tool, pattern in (
                    (ToolName.GET_TELEMETRY_SUMMARY, r"telemetry|speeds?\b|signals?"),
                    (ToolName.GET_FAILURE_CLUSTER, r"cluster|similar"),
                    (
                        ToolName.GET_SAFETY_METRICS,
                        r"metric|verdict|violat|requirement|collision|time[- ]to|happen|fail",
                    ),
                    (ToolName.GET_RUN_DETAILS, r"details|seed|scenario|controller|simulator"),
                )
                if _found(pattern, view.request)
            ]
            wanted = asked or wanted
        return [ToolCall(tool=tool, arguments={"run_id": run_id}) for tool in wanted]

    def next_experiment(self, view: View) -> ExperimentDecision:
        """Test the most suspicious open hypothesis; minimize last, if asked for."""
        task, run_id = view.interpretation, view.run_id
        failed = {
            r.call.model_dump_json() for r in view.results if r.status is not ToolStatus.OK
        } | {a.request.call.model_dump_json() for a in view.approvals if not a.approved}
        calls: list[tuple[ToolCall, str]] = []
        if task.goal is Goal.INVESTIGATE:
            pending = [
                h.hypothesis
                for h in view.hypotheses
                if not h.tested
                and (
                    not task.components
                    or set(h.hypothesis.components) == set(task.components)
                    or (
                        len(h.hypothesis.components) == 1
                        and h.hypothesis.components[0] in task.components
                    )
                )
            ]
            strategy = RuleGuidedStrategy()
            while pending:
                chosen = strategy.choose(pending)
                pending.remove(chosen)
                parts = chosen.test_intervention().restore_nominal
                call = ToolCall(
                    tool=ToolName.RUN_COUNTERFACTUAL,
                    arguments={"run_id": run_id, "components": [c.value for c in parts]},
                )
                calls.append((call, f"{chosen.hypothesis_id} is the most suspicious open one"))
        if task.goal is Goal.MINIMIZE or task.also_minimize:
            done = any(
                r.call.tool is ToolName.MINIMIZE_SCENARIO and r.status is ToolStatus.OK
                for r in view.results
            )
            size = min(view.config.minimization_simulations, view.remaining_simulations)
            if not done and size >= 2:
                call = ToolCall(
                    tool=ToolName.MINIMIZE_SCENARIO,
                    arguments={"run_id": run_id, "max_simulations": size},
                )
                calls.append((call, "the request asks for a smaller scenario"))
        for call, reason in calls:
            if call.model_dump_json() not in failed:
                return ExperimentDecision(call=call, reason=reason)
        return ExperimentDecision(call=None, reason="nothing is left to test")

    def write_findings(self, view: View, problems: Sequence[str]) -> list[AgentFinding]:
        """Word the evidence with fixed sentences."""
        return observations(view) + [hypothesis_finding(view, h) for h in view.hypotheses]


# Fixed sentences.


def _number(item: EvidenceItem) -> str:
    assert not isinstance(item.value, str)
    value = float(item.value)
    text = str(int(value)) if value.is_integer() and item.unit is None else f"{value:.2f}"
    return f"{text} {item.unit}" if item.unit else text


_FACTS: Final[tuple[tuple[ToolName, str, str], ...]] = (
    (ToolName.GET_RUN_DETAILS, "scenario_type", "The scenario type is {}."),
    (ToolName.GET_RUN_DETAILS, "seed", "The seed is {}."),
    (ToolName.GET_RUN_DETAILS, "traffic_vehicles", "The number of traffic vehicles is {}."),
    (ToolName.GET_RUN_DETAILS, "duration_s", "The scenario is planned to last {}."),
    (ToolName.GET_SAFETY_METRICS, "verdict", "The safety oracle's verdict is {}."),
    (ToolName.GET_SAFETY_METRICS, "failure_mode", "The most severe violation is {}."),
    (ToolName.GET_SAFETY_METRICS, "violated_requirement_ids", "Violated requirements: {}."),
    (ToolName.GET_SAFETY_METRICS, "first_violation_time_s", "The first violation is at {}."),
    (ToolName.GET_SAFETY_METRICS, "collision_time_s", "A collision is recorded at {}."),
    (
        ToolName.GET_SAFETY_METRICS,
        "min_observed_distance_m",
        "The smallest observed gap is {}; a sensing error would distort it.",
    ),
    (
        ToolName.GET_SAFETY_METRICS,
        "min_perceived_ttc_s",
        "The smallest time to collision that the controller perceived is {}.",
    ),
    (ToolName.GET_TELEMETRY_SUMMARY, "max_speed_mps", "The highest measured ego speed is {}."),
    (
        ToolName.GET_TELEMETRY_SUMMARY,
        "ego_speed_at_violation_mps",
        "The measured ego speed at the first violation is {}.",
    ),
    (ToolName.GET_REGRESSION_RESULTS, "cases_satisfied", "Regression cases satisfied: {}."),
    (ToolName.GET_REGRESSION_RESULTS, "cases", "Regression cases run: {}."),
    (ToolName.MINIMIZE_SCENARIO, "minimization_status", "The minimization ended as {}."),
    (
        ToolName.MINIMIZE_SCENARIO,
        "original_complexity",
        "The complexity of the original scenario is {}.",
    ),
    (
        ToolName.MINIMIZE_SCENARIO,
        "minimized_complexity",
        "The complexity of the minimized scenario is {}.",
    ),
)
"""Values worth a sentence of their own, by tool and metric."""


def observations(view: View) -> list[AgentFinding]:
    """Return one plain sentence per important recorded value."""
    found = []
    for tool, metric, sentence in _FACTS:
        for item in view.evidence:
            if (item.source, item.metric) != (tool, metric):
                continue
            text = item.value if isinstance(item.value, str) else _number(item)
            found.append(_observation(sentence.format(text), item))
    for item in view.evidence:
        if item.metric == "failure_mode" and item.source is ToolName.LIST_FAILED_RUNS:
            if view.run_id is None:
                found.append(_observation(f"{item.run_id} failed with {item.value}.", item))
        elif item.source is ToolName.GET_REGRESSION_RESULTS and item.metric == "outcome":
            case = next(e for e in view.evidence if e.run_id == item.run_id and e.metric == "case")
            found.append(_observation(f"Case {case.value}: {item.value}.", case, item))
        elif item.source is ToolName.GET_FAILURE_CLUSTER and item.metric.endswith(".is_noise"):
            size = next(
                e
                for e in view.evidence
                if e.metric == f"{item.metric.removesuffix('.is_noise')}.runs"
            )
            text = (
                f"The clustering leaves the run unclassified ({item.metric})."
                if item.value == "yes"
                else f"The run is in a cluster of {_number(size)} runs ({size.metric})."
            )
            found.append(_observation(text, item, size))
    return found


def _observation(statement: str, *items: EvidenceItem) -> AgentFinding:
    return AgentFinding(
        kind=ClaimKind.OBSERVATION,
        statement=statement,
        evidence=tuple(EvidenceRef(run_id=i.run_id, metric=i.metric) for i in items),
    )


_EFFECTS: Final[Mapping[EvidenceEffect, str]] = {
    EvidenceEffect.FAILURE_REMOVED: "the run passes every requirement",
    EvidenceEffect.FAILURE_REDUCED: "the run still fails, but less severely or later",
    EvidenceEffect.FAILURE_CHANGED: "the run fails differently",
    EvidenceEffect.FAILURE_REMAINS: "the run changes and the failure stays",
    EvidenceEffect.NO_CHANGE: "nothing changes at all",
    EvidenceEffect.UNUSABLE: "the run could not be judged",
}
_CLAIM_OF_STATUS: Final = {status: kind for kind, status in STATUS_OF_CLAIM.items()}
_LABELS: Final = {
    ClaimKind.SUPPORTED_CONTRIBUTING_FACTOR: "is a supported contributing factor in this scenario",
    ClaimKind.NOT_SUPPORTED: "is not supported as a contributing factor",
    ClaimKind.INCONCLUSIVE: "stays inconclusive",
}


def hypothesis_finding(view: View, state: HypothesisState) -> AgentFinding:
    """Return the sentence that states a hypothesis' status and cites its runs."""
    hypothesis = state.hypothesis
    kind = _CLAIM_OF_STATUS[state.status]
    subject = subject_of(hypothesis)
    repair = "every component" if not hypothesis.components else subject
    if not hypothesis.components:
        subject = subject[0].upper() + subject[1:]
    elif len(hypothesis.components) == 2:
        subject = f"The pair {subject}"
    if kind is ClaimKind.CANDIDATE_HYPOTHESIS:
        metric = f"{hypothesis.hypothesis_id}.suspicion"
        run_id = next(i.run_id for i in view.evidence if i.metric == metric)
        return AgentFinding(
            kind=kind,
            statement=f"{subject} is a candidate that was not tested.",
            hypothesis_id=hypothesis.hypothesis_id,
            evidence=(EvidenceRef(run_id=run_id, metric=metric),),
        )
    result = next(
        r
        for r in view.results
        if r.effect is not None and r.run_ids and r.run_ids[0] == state.run_ids[-1]
    )
    assert result.effect is not None
    return AgentFinding(
        kind=kind,
        statement=f"{subject} {_LABELS[kind]}: with {repair} restored to nominal, "
        f"{_EFFECTS[result.effect]}.",
        hypothesis_id=hypothesis.hypothesis_id,
        evidence=tuple(
            EvidenceRef(run_id=state.run_ids[-1], metric=metric)
            for metric in ("effect_on_failure", "restored_components", "verdict")
        ),
    )
