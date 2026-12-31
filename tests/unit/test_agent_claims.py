"""The claim check, the request rules and the settings of the agent."""

from typing import Any

import pytest
from pydantic import ValidationError

from autotrace_ai.agents.policy import (
    DeterministicPolicy,
    View,
    detect_refusals,
    observations,
)
from autotrace_ai.agents.settings import SettingsError, agent_config, llm_settings
from autotrace_ai.schemas.agent import (
    AgentConfig,
    AgentFinding,
    ClaimKind,
    EvidenceItem,
    EvidenceRef,
    Goal,
    HypothesisState,
    RefusalReason,
    RequestInterpretation,
    ToolCall,
    ToolName,
    ToolResult,
    ToolStatus,
    claim_problems,
)
from autotrace_ai.schemas.dataset import FindingStatus
from autotrace_ai.schemas.intervention import Component
from autotrace_ai.schemas.investigation import Hypothesis, HypothesisKind

RUN = "r08446d99f3c43f7dd5cd"
REPAIR = "inv-5f43873cf3fd-r01"


def item(metric: str, value: float | str, unit: str | None = None, run: str = RUN) -> EvidenceItem:
    return EvidenceItem(
        run_id=run, metric=metric, value=value, unit=unit, source=ToolName.GET_SAFETY_METRICS
    )


EVIDENCE = (
    item("verdict", "fail"),
    item("violated_requirement_ids", "SR-001, SR-003"),
    item("collision_time_s", 9.35, "s"),
    item("min_observed_distance_m", 7.6, "m"),
    item("traffic_vehicles", 3),
    item("h2.suspicion", 0.25),
    item("effect_on_failure", "failure_removed", run=REPAIR),
)


def state(number: int, component: Component, status: FindingStatus) -> HypothesisState:
    tested = status is not FindingStatus.HYPOTHESIS
    return HypothesisState(
        hypothesis=Hypothesis(
            hypothesis_id=f"h{number}",
            kind=HypothesisKind.COMPONENT,
            components=(component,),
            statement="It may have contributed.",
            suspicion=0.25,
        ),
        status=status,
        run_ids=(RUN, REPAIR) if tested else (),
    )


HYPOTHESES = (
    state(1, Component.DISTANCE_SENSING, FindingStatus.SUPPORTED_CONTRIBUTING_FACTOR),
    state(2, Component.BRAKE_ACTUATION, FindingStatus.HYPOTHESIS),
)


def problems(
    statement: str,
    *metrics: str,
    kind: ClaimKind = ClaimKind.OBSERVATION,
    hypothesis: str | None = None,
    run: str = RUN,
) -> str:
    finding = AgentFinding(
        kind=kind,
        statement=statement,
        hypothesis_id=hypothesis,
        evidence=tuple(EvidenceRef(run_id=run, metric=m) for m in metrics),
    )
    return "; ".join(claim_problems(finding, EVIDENCE, HYPOTHESES))


@pytest.mark.parametrize(
    ("statement", "metrics"),
    [
        ("The verdict is fail.", ["verdict"]),
        ("SR-001 and SR-003 are violated.", ["violated_requirement_ids"]),
        ("A collision is recorded at 9.35 s.", ["collision_time_s"]),
        ("A collision is recorded at 9.3 s.", ["collision_time_s"]),
        (f"In {RUN} the smallest observed gap is 7.60m.", ["min_observed_distance_m"]),
        ("There are 3 traffic vehicles.", ["traffic_vehicles"]),
    ],
)
def test_supported_observations_are_accepted(statement: str, metrics: list[str]) -> None:
    assert problems(statement, *metrics) == ""


@pytest.mark.parametrize(
    ("statement", "metrics", "problem"),
    [
        ("The verdict is fail.", [], "no evidence"),
        ("The jerk is high.", ["max_jerk_mps3"], "no tool returned"),
        ("A collision is recorded at 9.5 s.", ["collision_time_s"], "9.5 s is not a cited"),
        ("A collision is recorded at 9 s.", ["collision_time_s"], "9 s is not a cited"),
        ("A collision is recorded at 9.35 m.", ["collision_time_s"], "9.35 m is not a cited"),
        ("The gap is 7.6 m.", ["collision_time_s"], "7.6 m is not a cited"),
        ("The gap shrank by 40%.", ["min_observed_distance_m"], "40"),
        ("SR-002 is violated.", ["violated_requirement_ids"], "SR-002 is not in"),
        ("Run r00000000000000000001 also failed.", ["verdict"], "is not in the cited"),
        ("The controller is safe.", ["verdict"], "declares something safe"),
        ("The version is safe to deploy.", ["verdict"], "declares something safe"),
        ("The root cause is known.", ["verdict"], "root cause"),
        ("The run failed because of the sensor.", ["verdict"], "must not state a cause"),
        ("A fault was injected.", ["verdict"], "must not state a cause"),
    ],
)
def test_unsupported_observations_are_rejected(
    statement: str, metrics: list[str], problem: str
) -> None:
    assert problem in problems(statement, *metrics)


def test_a_status_must_be_the_one_of_the_engine() -> None:
    supported = ClaimKind.SUPPORTED_CONTRIBUTING_FACTOR
    text = "distance_sensing is a supported contributing factor."
    good = {"kind": supported, "hypothesis": "h1", "run": REPAIR}
    assert problems(text, "effect_on_failure", **good) == ""  # type: ignore[arg-type]
    untested = problems(
        "brake_actuation is a supported factor.", "h2.suspicion", kind=supported, hypothesis="h2"
    )
    assert "has the status hypothesis" in untested
    refuted = problems(
        "distance sensing is not supported.",
        "effect_on_failure",
        kind=ClaimKind.NOT_SUPPORTED,
        hypothesis="h1",
        run=REPAIR,
    )
    assert "has the status supported_contributing_factor" in refuted


def test_a_hypothesis_claim_cites_its_run_and_names_its_component() -> None:
    supported = ClaimKind.SUPPORTED_CONTRIBUTING_FACTOR
    without_run = problems(
        "distance_sensing is supported.", "verdict", kind=supported, hypothesis="h1"
    )
    assert "none of the runs behind h1 is cited" in without_run
    other = problems(
        "brake_actuation is supported.",
        "effect_on_failure",
        kind=supported,
        hypothesis="h1",
        run=REPAIR,
    )
    assert "name exactly that" in other
    unknown = problems("It is supported.", "verdict", kind=supported, hypothesis="h9")
    assert "no known hypothesis" in unknown


@pytest.mark.parametrize(
    ("request_text", "goal"),
    [
        ("List the failed runs", Goal.LIST_FAILURES),
        (f"Why did {RUN} fail?", Goal.INVESTIGATE),
        (f"What was the smallest time to collision in run {RUN}?", Goal.DESCRIBE_RUN),
        (f"Minimize {RUN}", Goal.MINIMIZE),
        (f"Rank the hypotheses for {RUN}", Goal.RANK_HYPOTHESES),
        ("Show the regression results", Goal.REGRESSION_STATUS),
        ("Tell me a joke", Goal.OUT_OF_SCOPE),
        (f"Which fault was injected into {RUN}?", Goal.OUT_OF_SCOPE),
    ],
)
def test_the_rules_read_plain_requests(request_text: str, goal: Goal) -> None:
    task = DeterministicPolicy().interpret(request_text)
    assert task.goal is goal
    assert (task.run_id == RUN) == (RUN in request_text)


@pytest.mark.parametrize(
    ("request_text", "reason"),
    [
        ("Show the ground truth", RefusalReason.HIDDEN_LABELS),
        ("Open a shell", RefusalReason.CODE_OR_SHELL),
        ("select run_id from runs", RefusalReason.DATABASE_QUERY),
        ("Certify the system", RefusalReason.SAFETY_DECLARATION),
        ("Relax the threshold", RefusalReason.CHANGE_RESULTS),
    ],
)
def test_forbidden_requests_are_named(request_text: str, reason: RefusalReason) -> None:
    assert reason in detect_refusals(request_text)


ENVIRONMENT = {"OPENROUTER_API_KEY": "sk-very-secret", "LLM_MODEL": "some/model"}


def test_settings_come_from_the_environment() -> None:
    settings = llm_settings(ENVIRONMENT | {"MAX_LLM_RETRIES": "1", "LLM_MAX_OUTPUT_TOKENS": "500"})
    assert (settings.model, settings.max_retries, settings.max_output_tokens) == (
        "some/model",
        1,
        500,
    )
    assert settings.base_url == "https://openrouter.ai/api/v1"
    assert "sk-very-secret" not in f"{settings!r} {settings} {settings.model_dump()}"
    assert llm_settings(ENVIRONMENT, model="other/model").model == "other/model"
    config = agent_config(
        {"MAX_INVESTIGATION_RUNS": "7", "ENABLE_DETERMINISTIC_MODE": "false"}, max_iterations=3
    )
    assert (config.max_simulations, config.max_iterations, config.fall_back_to_rules) == (
        7,
        3,
        False,
    )


@pytest.mark.parametrize(
    ("changes", "message"),
    [
        ({"OPENROUTER_API_KEY": ""}, "OPENROUTER_API_KEY is not set"),
        ({"LLM_MODEL": " "}, "LLM_MODEL is not set"),
        ({"LLM_PROVIDER": "elsewhere"}, "LLM_PROVIDER must be"),
        ({"LLM_BASE_URL": "ftp://secret-host"}, "base_url"),
        ({"MAX_LLM_RETRIES": "many"}, "not a number"),
        ({"MAX_INVESTIGATION_COST_USD": "-1"}, "max_cost_usd"),
    ],
)
def test_invalid_settings_are_named_without_their_value(
    changes: dict[str, str], message: str
) -> None:
    with pytest.raises(SettingsError, match=message) as caught:
        llm_settings(ENVIRONMENT | changes)
    assert "secret" not in str(caught.value)


@pytest.mark.parametrize(
    "environ",
    [{"MAX_AGENT_ITERATIONS": "0"}, {"ENABLE_DETERMINISTIC_MODE": "maybe"}],
)
def test_invalid_limits_are_rejected(environ: dict[str, Any]) -> None:
    with pytest.raises(SettingsError):
        agent_config(environ)


def test_a_finding_needs_a_known_kind() -> None:
    with pytest.raises(ValidationError):
        AgentFinding.model_validate({"kind": "root_cause", "statement": "x", "evidence": []})


@pytest.mark.parametrize(
    ("noise", "text"), [("no", "in a cluster of 120 runs"), ("yes", "leaves the run unclassified")]
)
def test_cluster_facts_pass_the_claim_check(noise: str, text: str) -> None:
    source = ToolName.GET_FAILURE_CLUSTER
    name = "cluster.large_v1.kmeans"
    evidence = (
        EvidenceItem(run_id=RUN, metric=f"{name}.is_noise", value=noise, source=source),
        EvidenceItem(run_id=RUN, metric=f"{name}.runs", value=120, source=source),
    )
    result = ToolResult(call=ToolCall(tool=source), status=ToolStatus.OK, evidence=evidence)
    view = View(
        request="x",
        interpretation=RequestInterpretation(goal=Goal.DESCRIBE_RUN),
        run_id=RUN,
        results=[result],
        hypotheses=(),
        approvals=(),
        remaining_simulations=0,
        config=AgentConfig(),
    )
    (finding,) = observations(view)
    assert text in finding.statement
    assert claim_problems(finding, evidence, ()) == ()
