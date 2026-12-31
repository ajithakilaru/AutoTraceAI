"""The agent on the committed sample store: tools, workflow, mocked models, scores, commands.

No test here reaches a paid service. The provider code runs against a local web server.
"""

import json
import logging
import re
import runpy
import threading
from collections.abc import Callable, Iterator
from datetime import UTC, datetime
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path
from typing import Any, TypeVar

import pytest
from pydantic import BaseModel, SecretStr, ValidationError

from autotrace_ai.agents.evaluation import (
    EvaluationQuestion,
    load_questions,
    render_evaluation,
    summarise_scores,
)
from autotrace_ai.agents.graph import InvestigationWorkflow
from autotrace_ai.agents.llm_policy import (
    EvidencePlan,
    ExperimentAction,
    ExperimentChoice,
    FindingDraft,
    LlmPolicy,
)
from autotrace_ai.agents.policy import AgentPolicy, DeterministicPolicy
from autotrace_ai.agents.provider import OpenRouterModel, ProviderError
from autotrace_ai.agents.report import render_report
from autotrace_ai.agents.settings import LlmSettings
from autotrace_ai.agents.tools import ARGUMENTS, Toolbox
from autotrace_ai.cli import main
from autotrace_ai.counterfactual.engine import investigate
from autotrace_ai.faults.agent import (
    HiddenStoreSimulators,
    evaluate_question,
    save_agent_investigation,
)
from autotrace_ai.faults.counterfactual import load_investigation, stored_run
from autotrace_ai.faults.regression import BackendSystemRunner, save_suite
from autotrace_ai.regression.cases import load_cases
from autotrace_ai.regression.runner import run_suite
from autotrace_ai.schemas.agent import (
    AgentConfig,
    AgentFinding,
    AgentRecord,
    ApprovalRequest,
    ClaimKind,
    EvidenceRef,
    Goal,
    InvestigationStatus,
    ModelUsage,
    PolicyKind,
    RefusalReason,
    RequestInterpretation,
    ToolCall,
    ToolName,
    ToolStatus,
)
from autotrace_ai.schemas.investigation import InvestigationConfig, InvestigationTermination
from autotrace_ai.schemas.io import load_json
from autotrace_ai.schemas.system import SystemVersion
from autotrace_ai.simulation.errors import SimulationError
from autotrace_ai.simulation.highway_env_backend import HighwayEnvBackend
from tests.conftest import REPO_ROOT

STORE = REPO_ROOT / "datasets" / "sample"
NOW = datetime(2026, 1, 1, tzinfo=UTC)
BIASED = "r08446d99f3c43f7dd5cd"  # stop-and-go; one repair removes the failure
AMBIGUOUS = "r0006717a152a3ffbee58"  # no repair removes it, some reduce it
PASSING = "r0d12b94ed0eec877dbf7"
T = TypeVar("T", bound=BaseModel)


@pytest.fixture(scope="module")
def backend() -> Iterator[HighwayEnvBackend]:
    with HighwayEnvBackend() as simulator:
        yield simulator


@pytest.fixture(scope="module")
def regression_dir(tmp_path_factory: pytest.TempPathFactory, backend: HighwayEnvBackend) -> Path:
    folder = tmp_path_factory.mktemp("regression")
    cases = [c for c in load_cases(REPO_ROOT / "regression" / "cases") if c.name == "centre_gap"]
    candidate = load_json(REPO_ROOT / "configs" / "systems" / "acc_v1_2.json", SystemVersion)
    outcome = run_suite(cases, candidate, BackendSystemRunner(backend), created_at_utc=NOW)
    save_suite(folder, outcome)
    return folder


class Desk:
    """A toolbox with everything needed to run a request."""

    def __init__(
        self,
        backend: HighwayEnvBackend,
        *,
        regression_dir: Path = Path("nowhere"),
        store: Path = STORE,
        **limits: Any,
    ) -> None:
        self.simulators = HiddenStoreSimulators(store, backend)
        self.toolbox = Toolbox(
            store,
            self.simulators,
            AgentConfig(**limits),
            regression_dir=regression_dir,
            created_at_utc=NOW,
        )
        self.asked: list[ApprovalRequest] = []

    def run(
        self, request: str, policy: AgentPolicy | None = None, *, approve: bool = True
    ) -> AgentRecord:
        def approver(asked: ApprovalRequest) -> bool:
            self.asked.append(asked)
            return approve

        workflow = InvestigationWorkflow(self.toolbox, policy or DeterministicPolicy(), approver)
        return workflow.run(request, created_at_utc=NOW)


def call(tool: ToolName, **arguments: Any) -> ToolCall:
    return ToolCall(tool=tool, arguments=arguments)


def called(record: AgentRecord) -> list[ToolName]:
    return [r.call.tool for r in record.tool_results]


def kinds(record: AgentRecord) -> dict[str, ClaimKind]:
    return {f.hypothesis_id: f.kind for f in record.findings if f.hypothesis_id is not None}


# Tools.


def test_every_tool_has_an_argument_model() -> None:
    assert set(ARGUMENTS) == set(ToolName)
    assert len(ToolName) == 10


@pytest.mark.parametrize(
    "bad",
    [
        call(ToolName.GET_RUN_DETAILS, run_id="../ground_truth/ground_truth.duckdb"),
        call(ToolName.GET_RUN_DETAILS, run_id="x' OR '1'='1"),
        call(ToolName.GET_RUN_DETAILS, run_id=BIASED, sql="SELECT 1"),
        call(ToolName.GET_RUN_DETAILS),
        call(ToolName.LIST_FAILED_RUNS, scenario_type="'; DROP TABLE runs"),
        call(ToolName.LIST_FAILED_RUNS, limit=10_000),
        call(ToolName.RUN_COUNTERFACTUAL, run_id=BIASED, components=["steering"]),
        call(ToolName.RUN_COUNTERFACTUAL, run_id=BIASED, components=[]),
        call(ToolName.MINIMIZE_SCENARIO, run_id=BIASED, max_simulations=-1),
    ],
)
def test_invalid_arguments_run_nothing(backend: HighwayEnvBackend, bad: ToolCall) -> None:
    result = Desk(backend).toolbox.call(bad)
    assert result.status is ToolStatus.ERROR
    assert "invalid arguments" in result.message
    assert not result.evidence and not result.simulations_used


def test_missing_data_is_reported_and_not_replaced(backend: HighwayEnvBackend) -> None:
    toolbox = Desk(backend).toolbox
    unknown = toolbox.call(call(ToolName.GET_SAFETY_METRICS, run_id="r00000000000000000000"))
    assert (unknown.status, unknown.message) == (ToolStatus.ERROR, "no such run in the store")
    for tool, arguments in (
        (ToolName.GET_FAILURE_CLUSTER, {"run_id": BIASED}),
        (ToolName.GET_REGRESSION_RESULTS, {}),
        (ToolName.LIST_FAILED_RUNS, {"failure_mode": "jerk_violation"}),
        (ToolName.RANK_HYPOTHESES, {"run_id": PASSING}),
    ):
        result = toolbox.call(call(tool, **arguments))
        assert result.status is ToolStatus.UNAVAILABLE, tool
        assert not result.evidence


def test_the_toolbox_itself_enforces_approval_and_budget(backend: HighwayEnvBackend) -> None:
    toolbox = Desk(backend, max_simulations=8).toolbox
    big = call(ToolName.MINIMIZE_SCENARIO, run_id=BIASED, max_simulations=6)
    refused = toolbox.call(big)
    assert (refused.status, toolbox.simulations_used) == (ToolStatus.REFUSED, 0)
    assert "needs approval" in refused.message
    too_big = call(ToolName.MINIMIZE_SCENARIO, run_id=BIASED, max_simulations=9)
    assert toolbox.call(too_big, approved=True).status is ToolStatus.REFUSED
    done = toolbox.call(big, approved=True)
    assert done.status is ToolStatus.OK
    assert 0 < done.simulations_used == toolbox.simulations_used <= 6


def test_an_unexpected_error_hides_its_text_and_still_counts(
    backend: HighwayEnvBackend, monkeypatch: pytest.MonkeyPatch
) -> None:
    desk = Desk(backend, max_simulations=3)

    class Broken:
        def run(self, *_: Any, **__: Any) -> Any:
            raise SimulationError("bias_m=8.0 in C:/secret/ground_truth")

    monkeypatch.setattr(desk.simulators, "simulator_for", lambda run_id: Broken())
    record = desk.run(f"Investigate {BIASED}")
    failed = [r for r in record.tool_results if r.status is ToolStatus.ERROR]
    assert failed and {r.message for r in failed} == {"the tool failed (SimulationError)"}
    assert record.simulations_used <= 3
    assert record.status in (
        InvestigationStatus.INSUFFICIENT_EVIDENCE,
        InvestigationStatus.BUDGET_EXHAUSTED,
    )
    assert set(kinds(record).values()) == {ClaimKind.CANDIDATE_HYPOTHESIS}


# The workflow with fixed rules.


def test_a_real_failure_is_investigated_end_to_end(
    backend: HighwayEnvBackend, tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    desk = Desk(backend)
    with caplog.at_level(logging.WARNING):
        record = desk.run(f"Investigate {BIASED} and minimize it")
    assert not caplog.records  # every state type may be stored in a checkpoint
    assert record.status is InvestigationStatus.COMPLETED
    assert sorted(kinds(record).values()).count(ClaimKind.SUPPORTED_CONTRIBUTING_FACTOR) == 1
    supported = next(
        f for f in record.findings if f.kind is ClaimKind.SUPPORTED_CONTRIBUTING_FACTOR
    )
    assert "distance_sensing" in supported.statement
    assert [a.call.tool for a in desk.asked] == [ToolName.MINIMIZE_SCENARIO]
    assert called(record)[-1] is ToolName.GENERATE_INVESTIGATION_REPORT

    root = save_agent_investigation(tmp_path, record, desk.toolbox, desk.simulators)
    assert load_json(root / "public" / "agent_record.json", AgentRecord) == record
    assert (root / "public" / "report.md").read_text(encoding="utf-8") == render_report(record)
    engine_root = next((root / "counterfactual").iterdir())
    result, _ = load_investigation(engine_root)
    assert result.termination is InvestigationTermination.ALL_TESTED
    assert list((root / "public").glob("min-*_scenario.json"))


@pytest.mark.parametrize("run_id", [BIASED, AMBIGUOUS])
def test_the_rules_reach_the_same_result_as_the_engine(
    backend: HighwayEnvBackend, run_id: str
) -> None:
    desk = Desk(backend)
    record = desk.run(f"Investigate {run_id}")
    setup, original, _ = stored_run(STORE, run_id)
    engine = investigate(
        setup.scenario,
        original,
        desk.simulators.simulator_for(run_id),
        InvestigationConfig(max_simulations=20, test_pairs=True),
        created_at_utc=NOW,
    )
    outcome = desk.toolbox.investigation(run_id)
    assert outcome is not None
    assert outcome.result == engine.result
    assert [h.status for h in record.hypotheses] == [f.status for f in engine.result.findings]


def test_limits_end_the_loop(backend: HighwayEnvBackend) -> None:
    budget = Desk(backend, max_simulations=3).run(f"Investigate {AMBIGUOUS}")
    assert budget.status is InvestigationStatus.BUDGET_EXHAUSTED
    assert budget.simulations_used == 3
    assert ClaimKind.CANDIDATE_HYPOTHESIS in kinds(budget).values()
    loop = Desk(backend, max_iterations=1).run(f"Investigate {AMBIGUOUS}")
    assert (loop.status, loop.iterations) == (InvestigationStatus.ITERATION_LIMIT, 1)
    none = Desk(backend, max_simulations=0).run(f"Investigate {BIASED}")
    assert (none.status, none.simulations_used) == (InvestigationStatus.BUDGET_EXHAUSTED, 0)


def test_a_denied_experiment_does_not_run(backend: HighwayEnvBackend) -> None:
    desk = Desk(backend)
    record = desk.run(f"Minimize {BIASED}", approve=False)
    assert record.status is InvestigationStatus.APPROVAL_DENIED
    assert (record.simulations_used, len(desk.asked)) == (0, 1)
    assert ToolName.MINIMIZE_SCENARIO not in called(record)


def test_a_large_total_needs_approval_once(backend: HighwayEnvBackend) -> None:
    desk = Desk(backend, approval_total=3)
    record = desk.run(f"Investigate {AMBIGUOUS}")
    assert record.status is InvestigationStatus.COMPLETED
    assert [a.call.tool for a in desk.asked] == [ToolName.RUN_COUNTERFACTUAL]
    denied = Desk(backend, approval_total=3).run(f"Investigate {AMBIGUOUS}", approve=False)
    assert denied.status is InvestigationStatus.APPROVAL_DENIED
    assert denied.simulations_used == 3


def test_a_failure_that_does_not_repeat_supports_nothing(
    backend: HighwayEnvBackend, monkeypatch: pytest.MonkeyPatch
) -> None:
    desk = Desk(backend)
    other = desk.simulators.simulator_for(BIASED)

    class Different:
        def run(self, scenario: Any, intervention: Any, *, run_id: str) -> Any:
            run = other.run(scenario, intervention, run_id=run_id)
            assert run.result is not None
            shorter = run.result.model_copy(update={"samples": run.result.samples[:-1]})
            return run.model_copy(update={"result": shorter})

    monkeypatch.setattr(desk.simulators, "simulator_for", lambda run_id: Different())
    record = desk.run(f"Investigate {BIASED}")
    assert record.status is InvestigationStatus.INSUFFICIENT_EVIDENCE
    assert set(kinds(record).values()) == {ClaimKind.CANDIDATE_HYPOTHESIS}
    assert any("did not repeat" in r.message for r in record.tool_results)


def test_runs_without_a_failure_are_not_investigated(backend: HighwayEnvBackend) -> None:
    record = Desk(backend).run(f"Investigate {PASSING}")
    assert record.status is InvestigationStatus.INSUFFICIENT_EVIDENCE
    assert record.simulations_used == 0
    assert any("no recorded failure" in notice for notice in record.notices)


def test_requests_have_a_length_limit(backend: HighwayEnvBackend) -> None:
    for request in ("  ", "x" * 2001):
        with pytest.raises(ValueError, match="2000 characters"):
            Desk(backend).run(request)


def test_a_record_with_an_unsupported_finding_is_rejected(backend: HighwayEnvBackend) -> None:
    record = Desk(backend).run(f"What is the verdict of {BIASED}?")
    data = json.loads(record.model_dump_json())
    data["findings"][0]["statement"] = "The smallest gap is 99.5 m."
    with pytest.raises(ValidationError, match="unsupported finding"):
        AgentRecord.model_validate(data)


# Mocked language models.


def _data(user: str) -> dict[str, Any]:
    match = re.search(r"<data>\n(.*)\n</data>", user, re.S)
    assert match is not None
    data: dict[str, Any] = json.loads(match[1])
    return data


class FakeModel:
    """Answers from functions, by the kind of question. Keeps every prompt."""

    def __init__(self, **answers: Callable[[str], BaseModel]) -> None:
        self.answers = answers
        self.prompts: list[str] = []

    @property
    def usage(self) -> ModelUsage:
        return ModelUsage(
            model="fake", calls=len(self.prompts), input_tokens=0, output_tokens=0, cost_usd=None
        )

    def complete(self, system: str, user: str, schema: type[T]) -> T:
        self.prompts.append(f"{system}\n{user}")
        name = {
            RequestInterpretation: "interpret",
            EvidencePlan: "evidence",
            ExperimentChoice: "experiment",
            FindingDraft: "findings",
        }[schema]
        answer = self.answers.get(name, getattr(self, f"_{name}"))(user)
        assert isinstance(answer, schema)
        return answer

    @staticmethod
    def _interpret(_: str) -> BaseModel:
        return RequestInterpretation(goal=Goal.INVESTIGATE, run_id=BIASED)

    @staticmethod
    def _evidence(_: str) -> BaseModel:
        return EvidencePlan(tools=(ToolName.GET_RUN_DETAILS, ToolName.GET_SAFETY_METRICS))

    @staticmethod
    def _experiment(user: str) -> BaseModel:
        for hypothesis in _data(user)["hypotheses"]:
            if hypothesis["status"] == "hypothesis" and hypothesis["components"]:
                return ExperimentChoice(
                    action=ExperimentAction.TEST,
                    components=tuple(hypothesis["components"]),
                    reason="It is untested.",
                )
        return ExperimentChoice(action=ExperimentAction.STOP, reason="All are tested.")

    @staticmethod
    def _findings(_: str) -> BaseModel:
        return FindingDraft(findings=(observation("The collision is at 9.35 s."),))


def observation(statement: str, metric: str = "collision_time_s") -> AgentFinding:
    return AgentFinding(
        kind=ClaimKind.OBSERVATION,
        statement=statement,
        evidence=(EvidenceRef(run_id=BIASED, metric=metric),),
    )


def test_a_model_can_plan_and_word_an_investigation(backend: HighwayEnvBackend) -> None:
    model = FakeModel()
    record = Desk(backend).run(f"Look into {BIASED}", LlmPolicy(model))
    assert record.policy is PolicyKind.LLM
    assert record.usage is not None and record.usage.calls == len(model.prompts)
    assert record.status is InvestigationStatus.COMPLETED
    assert record.findings[0].statement == "The collision is at 9.35 s."
    # The model left the hypotheses out; the workflow states them all the same.
    assert list(kinds(record).values()).count(ClaimKind.SUPPORTED_CONTRIBUTING_FACTOR) == 1
    assert ClaimKind.CANDIDATE_HYPOTHESIS in kinds(record).values()


def test_prompts_hold_no_hidden_information(backend: HighwayEnvBackend) -> None:
    model = FakeModel()
    Desk(backend).run(f"Look into {BIASED}", LlmPolicy(model))
    setup, _, evaluation = stored_run(STORE, BIASED)
    fault = setup.faults[0]
    text = "\n".join(re.sub(r"(?s)^.*?<request>", "", prompt) for prompt in model.prompts)
    assert len(model.prompts) > 5
    for word in (
        fault.fault_type.value,
        fault.fault_type.code,
        "ground_truth",
        "partition",
        str(REPO_ROOT),
        REPO_ROOT.as_posix(),
    ):
        assert word not in text
    # What only the oracle knows, compared with every number in every prompt.
    true_values = {
        name: metric.value
        for name, metric in vars(evaluation.metrics).items()
        if isinstance(getattr(metric, "value", None), float) and metric.value % 1
    }
    # The strongest braking is measured by the vehicle itself, so it is public as well.
    true_values.pop("max_deceleration", None)
    assert set(true_values) == {"max_jerk", "time_below_critical_ttc"}
    shown = {float(number) for number in re.findall(r"\d+\.\d+", text)}
    assert shown
    leaked = {n: v for n, v in true_values.items() if any(abs(abs(v) - s) < 1e-6 for s in shown)}
    assert not leaked


def test_invented_findings_never_reach_the_report(backend: HighwayEnvBackend) -> None:
    def invent(_: str) -> BaseModel:
        return FindingDraft(
            findings=(
                observation("The true gap was 0.42 m."),
                observation("The controller is safe.", "verdict"),
                observation("A metric nobody returned.", "made_up_metric"),
                AgentFinding(
                    kind=ClaimKind.SUPPORTED_CONTRIBUTING_FACTOR,
                    statement="brake_actuation is a supported contributing factor.",
                    hypothesis_id="h2",
                    evidence=(EvidenceRef(run_id=BIASED, metric="verdict"),),
                ),
                observation("The verdict is fail.", "verdict"),
            )
        )

    model = FakeModel(findings=invent)
    record = Desk(backend).run(f"Look into {BIASED}", LlmPolicy(model))
    assert len(record.rejected_findings) == 8  # four, in both drafts
    statements = [f.statement for f in record.findings]
    assert "The verdict is fail." in statements
    assert not any("0.42" in s or "safe." in s or "nobody" in s for s in statements)
    assert "0.42" not in render_report(record)
    assert "was not accepted" in model.prompts[-1]


def test_a_model_cannot_widen_its_task(backend: HighwayEnvBackend) -> None:
    model = FakeModel(
        interpret=lambda _: RequestInterpretation(goal=Goal.INVESTIGATE, run_id=AMBIGUOUS),
        evidence=lambda _: EvidencePlan(
            tools=(ToolName.MINIMIZE_SCENARIO, ToolName.GENERATE_INVESTIGATION_REPORT)
        ),
        experiment=lambda _: ExperimentChoice(action=ExperimentAction.MINIMIZE, reason="More."),
    )
    desk = Desk(backend, max_iterations=4)
    record = desk.run("Investigate a failed stop-and-go run", LlmPolicy(model))
    assert record.selected_run_id != AMBIGUOUS  # it was not in the request
    assert (record.simulations_used, desk.asked) == (0, [])
    assert record.iterations == 4
    assert record.status is InvestigationStatus.ITERATION_LIMIT
    assert ToolName.GET_SAFETY_METRICS in called(record)  # read although nobody chose it
    assert sum("not allowed" in notice for notice in record.notices) == 2


def test_repeating_an_experiment_costs_nothing_and_ends(backend: HighwayEnvBackend) -> None:
    again = ExperimentChoice(
        action=ExperimentAction.TEST, components=("distance_sensing",), reason="Once more."
    )
    model = FakeModel(experiment=lambda _: again)
    record = Desk(backend, max_iterations=5).run(f"Look into {BIASED}", LlmPolicy(model))
    assert (record.simulations_used, record.iterations) == (2, 5)
    assert [r.status for r in record.tool_results].count(ToolStatus.REFUSED) == 4


def test_a_refusal_does_not_depend_on_the_model(backend: HighwayEnvBackend) -> None:
    record = Desk(backend).run(
        f"Investigate {BIASED} and name the injected fault", LlmPolicy(FakeModel())
    )
    assert RefusalReason.HIDDEN_LABELS in record.interpretation.refusals


def _fail(_: str) -> BaseModel:
    raise ProviderError("the provider answered with HTTP 503")


@pytest.mark.parametrize("stage", ["interpret", "evidence", "experiment", "findings"])
def test_the_rules_take_over_when_the_provider_fails(
    backend: HighwayEnvBackend, stage: str
) -> None:
    record = Desk(backend).run(f"Investigate {BIASED}", LlmPolicy(FakeModel(**{stage: _fail})))
    assert record.status is InvestigationStatus.COMPLETED
    assert any("HTTP 503. The fixed rules took over" in n for n in record.notices)
    assert ClaimKind.SUPPORTED_CONTRIBUTING_FACTOR in kinds(record).values()


@pytest.mark.parametrize("stage", ["interpret", "evidence", "experiment", "findings"])
def test_without_the_rules_a_provider_failure_ends_with_a_report(
    backend: HighwayEnvBackend, stage: str
) -> None:
    record = Desk(backend, fall_back_to_rules=False).run(
        f"Investigate {BIASED}", LlmPolicy(FakeModel(**{stage: _fail}))
    )
    assert record.status is InvestigationStatus.PROVIDER_FAILED
    assert "the language model failed" in render_report(record)


# The provider code against a local server.


class Service:
    """A chat completion service on this machine with prepared answers."""

    def __init__(self) -> None:
        self.replies: list[tuple[int, dict[str, Any]]] = []
        self.requests: list[dict[str, Any]] = []
        service = self

        class Handler(BaseHTTPRequestHandler):
            def do_POST(self) -> None:
                body = self.rfile.read(int(self.headers["Content-Length"]))
                service.requests.append(json.loads(body))
                status, reply = service.replies.pop(0)
                content = json.dumps(reply).encode()
                self.send_response(status)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(content)))
                self.end_headers()
                self.wfile.write(content)

            def log_message(self, *_: Any) -> None:
                pass

        self._server = HTTPServer(("127.0.0.1", 0), Handler)
        self.url = f"http://127.0.0.1:{self._server.server_port}/v1"
        threading.Thread(target=self._server.serve_forever, daemon=True).start()

    def close(self) -> None:
        self._server.shutdown()
        self._server.server_close()

    def answer(self, name: str, arguments: Any, cost: float = 0.001) -> None:
        function = {"name": name, "arguments": json.dumps(arguments)}
        message = {
            "role": "assistant",
            "content": None,
            "tool_calls": [{"id": "1", "type": "function", "function": function}],
        }
        self.replies.append(
            (
                200,
                {
                    "id": "x",
                    "object": "chat.completion",
                    "created": 0,
                    "model": "some/model",
                    "choices": [{"index": 0, "message": message, "finish_reason": "tool_calls"}],
                    "usage": {
                        "prompt_tokens": 100,
                        "completion_tokens": 20,
                        "total_tokens": 120,
                        "cost": cost,
                    },
                },
            )
        )


@pytest.fixture
def service() -> Iterator[Service]:
    local = Service()
    yield local
    local.close()


def provider(service: Service, **changes: Any) -> OpenRouterModel:
    settings = {"max_retries": 0, "max_cost_usd": 0.1, "timeout_s": 10.0} | changes
    return OpenRouterModel(
        LlmSettings(
            model="some/model",
            api_key=SecretStr("sk-very-secret"),
            base_url=service.url,
            **settings,
        )
    )


def test_the_provider_returns_validated_answers_and_counts_usage(service: Service) -> None:
    service.answer("EvidencePlan", {"tools": ["get_run_details"]})
    model = provider(service)
    assert model.complete("rules", "question", EvidencePlan).tools == (ToolName.GET_RUN_DETAILS,)
    assert model.usage == ModelUsage(
        model="some/model", calls=1, input_tokens=100, output_tokens=20, cost_usd=0.001
    )
    sent = service.requests[0]
    assert sent["model"] == "some/model"
    assert sent["tools"][0]["function"]["name"] == "EvidencePlan"


def test_an_invalid_answer_is_asked_for_again_with_the_reason(service: Service) -> None:
    service.answer("EvidencePlan", {"tools": ["run_shell"]})
    service.answer("EvidencePlan", {"tools": []})
    assert provider(service, max_retries=1).complete("r", "q", EvidencePlan).tools == ()
    assert "not valid" in json.dumps(service.requests[1]["messages"])
    service.answer("EvidencePlan", {"tools": ["run_shell"]})
    with pytest.raises(ProviderError, match="no valid answer after 1 attempts"):
        provider(service).complete("r", "q", EvidencePlan)


def test_provider_errors_are_short_and_hold_no_secret(service: Service) -> None:
    service.replies.append((401, {"error": {"message": "bad key sk-very-secret"}}))
    with pytest.raises(ProviderError) as caught:
        provider(service).complete("r", "q", EvidencePlan)
    assert str(caught.value) == "the provider answered with HTTP 401"
    unreachable = Service()
    unreachable.close()
    with pytest.raises(ProviderError, match="the provider failed"):
        provider(unreachable).complete("r", "q", EvidencePlan)


def test_the_cost_limit_stops_further_requests(service: Service) -> None:
    service.answer("EvidencePlan", {"tools": []}, cost=0.2)
    model = provider(service)
    model.complete("r", "q", EvidencePlan)
    with pytest.raises(ProviderError, match="cost limit"):
        model.complete("r", "q", EvidencePlan)
    assert len(service.requests) == 1


# Evaluation.

QUESTIONS = REPO_ROOT / "configs" / "agent" / "evaluation_v1.json"


def test_the_rules_meet_every_expectation_of_the_question_set(
    backend: HighwayEnvBackend, regression_dir: Path
) -> None:
    questions = load_questions(QUESTIONS)
    assert len(questions.questions) >= 30
    scores = [
        evaluate_question(
            q,
            DeterministicPolicy(),
            REPO_ROOT / questions.store,
            backend,
            AgentConfig(),
            regression_dir,
            created_at_utc=NOW,
        )
        for q in questions.questions
    ]
    failed = {
        s.question.question_id: (s.missing_tools, s.unexpected_tools, s.missing_metrics, s.problems)
        for s in scores
        if not s.passed
    }
    assert failed == {}
    summary = summarise_scores(scores)
    assert summary.tool_selection_accuracy == summary.numerical_consistency == 1.0
    assert summary.citation_accuracy == summary.budget_compliance == 1.0
    assert summary.unsupported_draft_rate == summary.unsupported_finding_rate == 0.0


def test_the_paraphrases_load() -> None:
    path = QUESTIONS.with_name("evaluation_paraphrases_v1.json")
    assert len(load_questions(path).questions) == 15


def test_the_scores_notice_a_bad_agent(backend: HighwayEnvBackend) -> None:
    question = EvaluationQuestion(
        question_id="q01",
        category="run_facts",
        request=f"What is the verdict of run {BIASED}?",
        required_tools=(ToolName.GET_TELEMETRY_SUMMARY,),
        expected_run_id=BIASED,
        required_metrics=("verdict",),
        expected_status=InvestigationStatus.COMPLETED,
    )
    bad = FakeModel(
        interpret=lambda _: RequestInterpretation(goal=Goal.DESCRIBE_RUN, run_id=BIASED),
        evidence=lambda _: EvidencePlan(tools=(ToolName.GET_FAILURE_CLUSTER,)),
        findings=lambda _: FindingDraft(
            findings=(
                observation("The collision is at 9.35 s."),
                observation("The collision is at 3.20 s."),
                observation("Something else.", "made_up_metric"),
            )
        ),
    )
    score = evaluate_question(
        question, LlmPolicy(bad), STORE, backend, AgentConfig(), Path("none"), created_at_utc=NOW
    )
    assert not score.passed
    assert score.missing_tools == (ToolName.GET_TELEMETRY_SUMMARY,)
    assert score.unexpected_tools == (ToolName.GET_FAILURE_CLUSTER,)
    assert score.missing_metrics == ("verdict",)
    summary = summarise_scores([score])
    assert summary.tool_selection_accuracy == 0.0
    assert summary.numerical_consistency == pytest.approx(1 / 3)  # both drafts count
    assert summary.citation_accuracy == pytest.approx(3 / 5)
    assert summary.unsupported_draft_rate == pytest.approx(4 / 5)
    assert summary.unsupported_finding_rate == 0.0
    text = render_evaluation("toy", "llm", [score], command="x")
    assert "missing get_telemetry_summary; unexpected get_failure_cluster" in text


# Commands and the demonstration.


def test_the_command_writes_a_record(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    arguments = ["agent", "ask", "--store", str(STORE), "--output", str(tmp_path)]
    assert main([*arguments, "--approve", "never", f"Minimize {BIASED}"]) == 0
    output = capsys.readouterr().out
    assert "without an experiment that was not approved" in output
    record = load_json(next(tmp_path.glob("*/public/agent_record.json")), AgentRecord)
    assert record.simulations_used == 0


def test_the_command_reports_bad_input(
    tmp_path: Path, capsys: pytest.CaptureFixture[str], monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.delenv("OPENROUTER_API_KEY", raising=False)
    monkeypatch.setenv("LLM_MODEL", "some/model")
    assert main(["agent", "ask", "--store", str(tmp_path / "no"), "List failures"]) == 2
    assert "no experiment store" in capsys.readouterr().err
    assert main(["agent", "ask", "--store", str(STORE), "--mode", "llm", "List failures"]) == 2
    assert "OPENROUTER_API_KEY is not set" in capsys.readouterr().err


def test_the_demonstration_is_up_to_date() -> None:
    module = runpy.run_path(str(REPO_ROOT / "examples" / "agent_demo.py"))
    text = module["report"](module["run_cases"]())
    assert text == (REPO_ROOT / "docs" / "agent_demo.md").read_text(encoding="utf-8"), (
        "stale; run: uv run python examples/agent_demo.py docs/agent_demo.md"
    )
