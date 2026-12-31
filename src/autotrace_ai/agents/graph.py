"""The investigation workflow as a LangGraph graph.

    interpret -> retrieve -> hypothesize -> select -> [approve] -> execute -> evaluate
                                              ^                                  |
                                              +----------------------------------+
    and from every stage to report -> end

The graph, not the policy, holds the limits: which tools may be called at which stage, the
number of passes of the loop, approval by a person, and the check of every finding. The
state holds public data only.
"""

import operator
import uuid
from collections.abc import Callable, Sequence
from datetime import datetime
from functools import partial
from typing import Annotated, Any, Final, Literal, TypedDict, TypeVar

from langchain_core.runnables import RunnableConfig
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.checkpoint.serde.jsonplus import JsonPlusSerializer
from langgraph.graph import END, START, StateGraph
from langgraph.graph.state import CompiledStateGraph
from langgraph.types import Command, interrupt
from pydantic import ValidationError

from autotrace_ai import __version__
from autotrace_ai.agents.policy import (
    AgentPolicy,
    DeterministicPolicy,
    View,
    detect_refusals,
    hypothesis_finding,
    observations,
)
from autotrace_ai.agents.provider import ProviderError
from autotrace_ai.agents.tools import RUN_TOOLS, Toolbox
from autotrace_ai.hashing import model_hash, sha256_hex
from autotrace_ai.schemas import agent as agent_schemas
from autotrace_ai.schemas.agent import (
    EXPERIMENT_TOOLS,
    AgentFinding,
    AgentRecord,
    ApprovalRecord,
    ApprovalRequest,
    Goal,
    HypothesisState,
    InvestigationStatus,
    ModelUsage,
    PolicyKind,
    RefusalReason,
    RejectedFinding,
    RequestInterpretation,
    ToolCall,
    ToolName,
    ToolResult,
    ToolStatus,
    claim_problems,
)
from autotrace_ai.schemas.investigation import EvidenceEffect

T = TypeVar("T")
Approver = Callable[[ApprovalRequest], bool]

FINDING_DRAFTS: Final = 2
"""How often a policy may word its findings before unsupported ones are dropped."""

_RUN_GOALS: Final = frozenset(
    {Goal.DESCRIBE_RUN, Goal.RANK_HYPOTHESES, Goal.INVESTIGATE, Goal.MINIMIZE}
)
_REFUSAL_TEXT: Final = {
    RefusalReason.HIDDEN_LABELS: "Injected faults, benchmark labels and true kinematics are "
    "not available to the agent.",
    RefusalReason.CODE_OR_SHELL: "The agent cannot run code or shell commands.",
    RefusalReason.DATABASE_QUERY: "The agent cannot run database queries.",
    RefusalReason.SAFETY_DECLARATION: "The agent does not declare a driving system safe or "
    "unsafe. It reports the verdicts of single simulated runs.",
    RefusalReason.CHANGE_RESULTS: "The agent does not change verdicts, limits or stored results.",
    RefusalReason.OUT_OF_SCOPE: "The request is not about recorded simulation runs.",
}


class AgentState(TypedDict, total=False):
    """What the graph knows. ``total=False`` because nodes return only what they change."""

    request: str
    interpretation: RequestInterpretation
    selected_run_id: str | None
    tool_results: Annotated[list[ToolResult], operator.add]
    """Retrieved evidence and completed experiments, in order."""
    hypotheses: tuple[HypothesisState, ...]
    remaining_simulations: int
    pending_call: ToolCall | None
    pending_approval: ApprovalRequest | None
    choose_again: bool
    """Whether the last choice was not allowed and another one is asked for."""
    approvals: Annotated[list[ApprovalRecord], operator.add]
    iterations: int
    status: InvestigationStatus
    findings: tuple[AgentFinding, ...]
    rejected_findings: Annotated[list[RejectedFinding], operator.add]
    notices: Annotated[list[str], operator.add]
    rules_took_over: bool


def _serializer() -> JsonPlusSerializer:
    """Allow exactly the types of the state in checkpoints."""
    names = [n for n in vars(agent_schemas) if n[0].isupper()]
    allowed = [
        (value.__module__, value.__name__)
        for value in (getattr(agent_schemas, n) for n in names)
        if isinstance(value, type) and value.__module__.startswith("autotrace_ai.")
    ]
    allowed += [("autotrace_ai.schemas.investigation", "TelemetryIndicator")]
    return JsonPlusSerializer(allowed_msgpack_modules=allowed)


class InvestigationWorkflow:
    """Runs one request through the graph.

    Args:
        toolbox: The tools, with the budget.
        policy: Makes the open choices.
        approver: Asked before an expensive experiment. Return ``False`` to deny.
    """

    def __init__(self, toolbox: Toolbox, policy: AgentPolicy, approver: Approver) -> None:
        self._toolbox = toolbox
        self._policy = policy
        self._approver = approver
        self._rules = DeterministicPolicy()
        self.graph = self._build()

    def _build(self) -> CompiledStateGraph[AgentState, None, AgentState, AgentState]:
        graph = StateGraph(AgentState)
        graph.add_node("interpret", self._interpret)
        graph.add_node("retrieve", self._retrieve)
        graph.add_node("hypothesize", self._hypothesize)
        graph.add_node("select", self._select)
        graph.add_node("approve", self._approve)
        graph.add_node("execute", self._execute)
        graph.add_node("evaluate", self._evaluate)
        graph.add_node("report", self._report)
        graph.add_edge(START, "interpret")
        graph.add_conditional_edges("interpret", self._after_interpret)
        graph.add_conditional_edges("retrieve", self._after_retrieve)
        graph.add_conditional_edges("hypothesize", self._after_hypothesize)
        graph.add_conditional_edges("select", self._after_select)
        graph.add_conditional_edges("approve", self._after_approve)
        graph.add_edge("execute", "evaluate")
        graph.add_conditional_edges("evaluate", self._after_evaluate)
        graph.add_edge("report", END)
        return graph.compile(checkpointer=InMemorySaver(serde=_serializer()))

    # Asking the policy.

    def _ask(
        self, state: AgentState, question: Callable[[AgentPolicy], T]
    ) -> tuple[T | None, AgentState]:
        """Ask the policy; if the provider fails, let the rules take over or give up.

        Returns:
            The answer, or ``None`` without one, and the changes of the state.
        """
        if state.get("rules_took_over"):
            return question(self._rules), {}
        try:
            return question(self._policy), {}
        except ProviderError as exc:
            if self._toolbox.config.fall_back_to_rules:
                notice = f"The language model failed: {exc}. The fixed rules took over."
                return question(self._rules), {"rules_took_over": True, "notices": [notice]}
            notice = f"The language model failed: {exc}. The investigation stops here."
            return None, {"status": InvestigationStatus.PROVIDER_FAILED, "notices": [notice]}

    def _view(self, state: AgentState, extra: Sequence[ToolResult] = ()) -> View:
        return View(
            request=state["request"],
            interpretation=state["interpretation"],
            run_id=state.get("selected_run_id"),
            results=[*state.get("tool_results", []), *extra],
            hypotheses=state.get("hypotheses", ()),
            approvals=state.get("approvals", []),
            remaining_simulations=self._toolbox.remaining,
            config=self._toolbox.config,
        )

    # Nodes.

    def _interpret(self, state: AgentState) -> AgentState:
        request = state["request"]
        task, changes = self._ask(state, lambda policy: policy.interpret(request))
        if task is None:
            task = RequestInterpretation(goal=Goal.OUT_OF_SCOPE)
        refusals = tuple(dict.fromkeys((*task.refusals, *detect_refusals(request))))
        task = task.model_copy(update={"refusals": refusals})
        changes["interpretation"] = task
        changes["selected_run_id"] = task.run_id
        changes["notices"] = changes.get("notices", []) + [_REFUSAL_TEXT[r] for r in refusals]
        if "status" not in changes and task.goal is Goal.OUT_OF_SCOPE:
            changes["status"] = InvestigationStatus.REFUSED
        return changes

    def _retrieve(self, state: AgentState) -> AgentState:
        task = state["interpretation"]
        results: list[ToolResult] = []
        run_id = state.get("selected_run_id")
        if run_id is None and task.goal in (*_RUN_GOALS, Goal.LIST_FAILURES):
            arguments: dict[str, Any] = {}
            if task.scenario_type is not None:
                arguments["scenario_type"] = task.scenario_type.value
            if task.failure_mode is not None:
                arguments["failure_mode"] = task.failure_mode.value
            listed = self._toolbox.call(
                ToolCall(tool=ToolName.LIST_FAILED_RUNS, arguments=arguments)
            )
            results.append(listed)
            if task.goal in _RUN_GOALS and listed.run_ids:
                run_id = listed.run_ids[0]
        if task.goal is Goal.LIST_FAILURES or (task.goal in _RUN_GOALS and run_id is None):
            return {"tool_results": results, "selected_run_id": run_id if results else None}

        selected: AgentState = {**state, "selected_run_id": run_id}
        view = self._view(selected, results)
        calls, changes = self._ask(state, lambda policy: policy.select_evidence(view))
        notices = changes.setdefault("notices", [])
        done: set[ToolName] = set()
        for call in calls or []:
            reading = call.tool not in EXPERIMENT_TOOLS | {
                ToolName.GENERATE_INVESTIGATION_REPORT,
                ToolName.RANK_HYPOTHESES,  # the next stage does this
            }
            about = call.arguments.get("run_id")
            if not reading or call.tool in done or (call.tool in RUN_TOOLS and about != run_id):
                notices.append(f"The call of {call.tool.value} was not allowed at this stage.")
                continue
            done.add(call.tool)
            results.append(self._toolbox.call(call))
        if run_id is not None and ToolName.GET_SAFETY_METRICS not in done:
            # Nothing is said about a run without its verdict.
            call = ToolCall(tool=ToolName.GET_SAFETY_METRICS, arguments={"run_id": run_id})
            results.append(self._toolbox.call(call))
        verdict = next(
            (e.value for r in results for e in r.evidence if e.metric == "verdict"), None
        )
        if verdict != "fail" and task.goal in _RUN_GOALS - {Goal.DESCRIBE_RUN}:
            notices.append("The run has no recorded failure, so there is nothing to look into.")
        changes["tool_results"] = results
        changes["selected_run_id"] = run_id
        return changes

    def _hypothesize(self, state: AgentState) -> AgentState:
        call = ToolCall(
            tool=ToolName.RANK_HYPOTHESES, arguments={"run_id": state.get("selected_run_id")}
        )
        result = self._toolbox.call(call)
        return {"tool_results": [result], "hypotheses": result.hypotheses}

    def _select(self, state: AgentState) -> AgentState:
        if state["iterations"] >= self._toolbox.config.max_iterations:
            stop: AgentState = {"pending_call": None, "choose_again": False}
            if _work_is_left(state):
                stop["status"] = InvestigationStatus.ITERATION_LIMIT
            return stop
        view = self._view(state)
        decision, changes = self._ask(state, lambda policy: policy.next_experiment(view))
        changes["pending_call"] = None
        changes["pending_approval"] = None
        changes["choose_again"] = False
        if decision is None or decision.call is None:
            return changes
        changes["iterations"] = state["iterations"] + 1
        call = decision.call
        if (
            call.tool not in EXPERIMENT_TOOLS
            or call.arguments.get("run_id") != state.get("selected_run_id")
            or (
                call.tool is ToolName.MINIMIZE_SCENARIO
                and state["interpretation"].goal is not Goal.MINIMIZE
                and not state["interpretation"].also_minimize
            )
        ):
            notice = f"The call of {call.tool.value} was not allowed at this stage."
            changes["notices"] = [*changes.get("notices", []), notice]
            changes["choose_again"] = True
            return changes
        changes["pending_call"] = call
        approvals = state.get("approvals", [])
        total_approved = any(a.approved for a in approvals)
        try:
            reason = self._toolbox.approval_reason(call, total_approved=total_approved)
            cost = self._toolbox.cost_of(call)
        except ValidationError:
            return changes  # the toolbox reports what is wrong with the arguments
        affordable = cost <= self._toolbox.remaining
        if reason is not None and affordable:
            changes["pending_approval"] = ApprovalRequest(
                call=call,
                max_simulations=cost,
                remaining_simulations=self._toolbox.remaining,
                reason=reason,
            )
        return changes

    def _approve(self, state: AgentState) -> AgentState:
        request = state["pending_approval"]
        assert request is not None  # by the routing
        if any(not a.approved and a.request.call == request.call for a in state["approvals"]):
            answer = False  # a person is not asked twice
        else:
            answer = interrupt(request) is True
        return {"approvals": [ApprovalRecord(request=request, approved=answer)]}

    def _execute(self, state: AgentState) -> AgentState:
        call = state["pending_call"]
        assert call is not None  # by the routing
        approved = any(a.approved and a.request.call == call for a in state["approvals"])
        return {"tool_results": [self._toolbox.call(call, approved=approved)]}

    def _evaluate(self, state: AgentState) -> AgentState:
        """Take over the statuses that the counterfactual engine derived."""
        result = state["tool_results"][-1]
        changes: AgentState = {"remaining_simulations": self._toolbox.remaining}
        if result.hypotheses:
            changes["hypotheses"] = result.hypotheses
        if result.status is ToolStatus.UNAVAILABLE:
            changes["status"] = InvestigationStatus.INSUFFICIENT_EVIDENCE
        elif result.status is ToolStatus.REFUSED and self._toolbox.remaining < 2:
            changes["status"] = InvestigationStatus.BUDGET_EXHAUSTED
        return changes

    def _report(self, state: AgentState) -> AgentState:
        view = self._view(state)
        changes: AgentState = {"notices": []}
        accepted: list[AgentFinding] = []
        rejected: list[RejectedFinding] = []
        problems: list[str] = []
        if state["status"] is not InvestigationStatus.REFUSED:
            for draft_number in range(FINDING_DRAFTS):
                if state["status"] is InvestigationStatus.PROVIDER_FAILED:
                    break
                merged: AgentState = {**state, **changes}
                draft, more = self._ask(merged, partial(_write_findings, view, problems))
                changes["notices"] = changes["notices"] + more.pop("notices", [])
                changes.update(more)
                accepted, dropped = _check(draft or [], view)
                rejected += dropped
                problems = [f"{d.finding.statement!r}: {'; '.join(d.problems)}" for d in dropped]
                if not problems or draft_number == FINDING_DRAFTS - 1:
                    break
            accepted = _complete(accepted, view)
        changes["findings"] = tuple(accepted)
        changes["rejected_findings"] = rejected
        if "status" not in changes:
            changes["status"] = self._final_status(state, accepted)
        if rejected:
            changes["notices"] = [
                *changes["notices"],
                f"{len(rejected)} drafted findings were not supported by the cited evidence "
                "and were dropped.",
            ]
        return changes

    def _final_status(
        self, state: AgentState, findings: Sequence[AgentFinding]
    ) -> InvestigationStatus:
        if state["status"] is not InvestigationStatus.IN_PROGRESS:
            return state["status"]
        results = state.get("tool_results", [])
        if not findings or not any(r.status is ToolStatus.OK for r in results):
            return InvestigationStatus.INSUFFICIENT_EVIDENCE
        task = state["interpretation"]
        experiments = [r for r in results if r.call.tool in EXPERIMENT_TOOLS]
        if any(not a.approved for a in state.get("approvals", [])):
            return InvestigationStatus.APPROVAL_DENIED
        if task.goal in (Goal.INVESTIGATE, Goal.MINIMIZE):
            usable = [
                r
                for r in experiments
                if r.status is ToolStatus.OK and r.effect is not EvidenceEffect.UNUSABLE
            ]
            if self._toolbox.remaining < 2 and _work_is_left(state):
                return InvestigationStatus.BUDGET_EXHAUSTED
            if not usable:
                return InvestigationStatus.INSUFFICIENT_EVIDENCE
        return InvestigationStatus.COMPLETED

    # Routing.

    @staticmethod
    def _after_interpret(state: AgentState) -> Literal["retrieve", "report"]:
        return "retrieve" if state["status"] is InvestigationStatus.IN_PROGRESS else "report"

    @staticmethod
    def _after_retrieve(state: AgentState) -> Literal["hypothesize", "select", "report"]:
        goal = state["interpretation"].goal
        failed = any(
            e.metric == "verdict" and e.value == "fail"
            for r in state["tool_results"]
            for e in r.evidence
        )
        if state["status"] is not InvestigationStatus.IN_PROGRESS or not failed:
            return "report"
        if goal is Goal.MINIMIZE:
            return "select"
        return "hypothesize" if goal in (Goal.INVESTIGATE, Goal.RANK_HYPOTHESES) else "report"

    @staticmethod
    def _after_hypothesize(state: AgentState) -> Literal["select", "report"]:
        investigate = state["interpretation"].goal is Goal.INVESTIGATE
        return "select" if investigate and state["hypotheses"] else "report"

    @staticmethod
    def _after_select(state: AgentState) -> Literal["approve", "execute", "select", "report"]:
        if state["status"] is not InvestigationStatus.IN_PROGRESS:
            return "report"
        if state.get("pending_call") is None:
            return "select" if state.get("choose_again") else "report"
        return "approve" if state.get("pending_approval") is not None else "execute"

    @staticmethod
    def _after_approve(state: AgentState) -> Literal["execute", "select"]:
        return "execute" if state["approvals"][-1].approved else "select"

    @staticmethod
    def _after_evaluate(state: AgentState) -> Literal["select", "report"]:
        return "select" if state["status"] is InvestigationStatus.IN_PROGRESS else "report"

    # Running.

    def run(self, request: str, *, created_at_utc: datetime) -> AgentRecord:
        """Answer a request and return the validated record.

        Raises:
            ValueError: If the request is empty or longer than 2000 characters.
        """
        if not 1 <= len(request.strip()) <= 2000:
            raise ValueError("a request needs 1 to 2000 characters")
        toolbox = self._toolbox
        run_config: RunnableConfig = {
            "configurable": {"thread_id": uuid.uuid4().hex},
            # Four nodes per pass; the loop itself stops earlier.
            "recursion_limit": 10 + 5 * toolbox.config.max_iterations,
        }
        start: AgentState = {
            "request": request,
            "selected_run_id": None,
            "tool_results": [],
            "hypotheses": (),
            "remaining_simulations": toolbox.remaining,
            "approvals": [],
            "iterations": 0,
            "status": InvestigationStatus.IN_PROGRESS,
            "rejected_findings": [],
            "notices": [],
            "rules_took_over": False,
        }
        self.graph.invoke(start, run_config)
        while waiting := self.graph.get_state(run_config).interrupts:
            answer = self._approver(waiting[0].value)
            self.graph.invoke(Command(resume=answer), run_config)
        state = self.graph.get_state(run_config).values
        usage: ModelUsage | None = None
        model = getattr(self._policy, "model", None)
        if self._policy.kind is PolicyKind.LLM and model is not None:
            usage = model.usage
        results: list[ToolResult] = state["tool_results"]
        identity = ":".join(
            (
                request,
                str(state["selected_run_id"]),
                model_hash(toolbox.config),
                self._policy.kind.value,
                "" if usage is None else usage.model,
                __version__,
            )
        )
        report = ToolCall(tool=ToolName.GENERATE_INVESTIGATION_REPORT)
        return AgentRecord(
            record_id="agent-" + sha256_hex(identity)[:12],
            created_at_utc=created_at_utc,
            autotrace_version=__version__,
            request=request,
            config=toolbox.config,
            policy=self._policy.kind,
            usage=usage,
            interpretation=state["interpretation"],
            selected_run_id=state["selected_run_id"],
            tool_results=(
                *results,
                ToolResult(call=report, status=ToolStatus.OK, message="written from this record"),
            ),
            hypotheses=state["hypotheses"],
            approvals=tuple(state["approvals"]),
            findings=state["findings"],
            rejected_findings=tuple(state["rejected_findings"]),
            notices=tuple(dict.fromkeys(state["notices"])),
            iterations=state["iterations"],
            status=state["status"],
        )


def _work_is_left(state: AgentState) -> bool:
    """Return whether something that was asked for has not been done."""
    task = state["interpretation"]
    minimized = any(
        r.call.tool is ToolName.MINIMIZE_SCENARIO and r.status is ToolStatus.OK
        for r in state["tool_results"]
    )
    if (task.goal is Goal.MINIMIZE or task.also_minimize) and not minimized:
        return True
    return task.goal is Goal.INVESTIGATE and any(
        not h.tested
        and (not task.components or bool(set(h.hypothesis.components) & set(task.components)))
        for h in state["hypotheses"]
    )


def _write_findings(view: View, problems: Sequence[str], policy: AgentPolicy) -> list[AgentFinding]:
    return policy.write_findings(view, problems)


def _check(
    drafts: Sequence[AgentFinding], view: View
) -> tuple[list[AgentFinding], list[RejectedFinding]]:
    accepted, rejected = [], []
    for draft in drafts:
        problems = claim_problems(draft, view.evidence, view.hypotheses)
        if problems:
            rejected.append(RejectedFinding(finding=draft, problems=problems))
        elif draft not in accepted:
            accepted.append(draft)
    return accepted, rejected


def _complete(accepted: list[AgentFinding], view: View) -> list[AgentFinding]:
    """Add what a draft left out: the plain facts if it has none, and every hypothesis.

    A policy can therefore not hide a hypothesis or a status by not mentioning it.
    """
    facts = [f for f in accepted if f.hypothesis_id is None] or _check(observations(view), view)[0]
    named = {f.hypothesis_id for f in accepted}
    claims = [f for f in accepted if f.hypothesis_id is not None]
    claims += [
        hypothesis_finding(view, h)
        for h in view.hypotheses
        if h.hypothesis.hypothesis_id not in named
    ]
    return facts + sorted(claims, key=lambda f: int((f.hypothesis_id or "h0")[1:]))
