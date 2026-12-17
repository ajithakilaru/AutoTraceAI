"""Measured safety evaluations of real runs, pinned.

Each expected value was measured with the sample configurations (seed 42, oracle
settings eval_v1) and is deterministic. The same numbers appear in
``docs/safety_metrics.md``, produced by ``examples/safety_metrics_report.py``.
"""

import functools
import json

import pytest

from autotrace_ai.ground_truth import (
    MetricStatus,
    RequirementStatus,
    SafetyEvaluation,
    TelemetryTable,
)
from autotrace_ai.safety.evaluator import evaluate_run
from autotrace_ai.safety.signature import failure_signature
from autotrace_ai.schemas import (
    FailureMode,
    FailureSignature,
    RequirementSet,
    SignatureEventKind,
    Verdict,
    load_json,
)
from tests.conftest import REPO_ROOT
from tests.safety_runs import recorded_run

EXTENDED = load_json(
    REPO_ROOT / "configs" / "safety" / "requirements_extended.json", RequirementSet
)


@functools.cache
def judged(
    scenario: str, fault: str = "nominal", extended: bool = False
) -> tuple[TelemetryTable, SafetyEvaluation, FailureSignature | None]:
    run = recorded_run(scenario, fault)
    table, evaluation = evaluate_run(
        run.scenario,
        run.result,
        run.outcome.trace,
        run.outcome.signals,
        requirements=EXTENDED.requirements if extended else None,
    )
    assert table is not None
    return table, evaluation, failure_signature(evaluation, table, run.result)


def test_nominal_emergency_braking_passes_with_measured_metrics() -> None:
    _, evaluation, signature = judged("emergency_braking")
    assert evaluation.verdict is Verdict.PASS
    assert signature is None
    metrics = evaluation.metrics
    assert metrics is not None
    assert not metrics.collision
    assert metrics.min_distance.value == pytest.approx(32.61, abs=0.005)
    assert metrics.min_distance.time_s == pytest.approx(9.6)
    assert metrics.min_time_to_collision.value == pytest.approx(5.39, abs=0.005)
    assert metrics.min_time_headway.value == pytest.approx(1.83, abs=0.005)
    assert metrics.max_brake_response_time.value == pytest.approx(0.3)
    assert metrics.max_brake_response_time.time_s == pytest.approx(5.1)
    assert metrics.max_deceleration.value == pytest.approx(8.0)
    assert metrics.time_below_critical_ttc.value == 0.0


def test_a_scenario_can_fail_without_any_fault() -> None:
    _, evaluation, signature = judged("cut_in_close")
    assert evaluation.verdict is Verdict.FAIL
    assert evaluation.first_violation_time_s == pytest.approx(5.3)
    metrics = evaluation.metrics
    assert metrics is not None
    assert metrics.collision_time_s == pytest.approx(6.05)
    assert metrics.collision_actor_id == "cut_in_vehicle"
    assert metrics.time_below_critical_ttc.value == pytest.approx(0.75)
    assert signature is not None
    assert signature.failure_mode is FailureMode.COLLISION
    assert signature.affected_actor_id == "cut_in_vehicle"
    assert signature.violated_requirement_ids == ("SR-001", "SR-002", "SR-004")
    kinds = [event.kind for event in signature.event_pattern]
    assert kinds.index(SignatureEventKind.SCENARIO_EVENT) < kinds.index(
        SignatureEventKind.AEB_ACTIVATED
    )
    assert kinds[-1] is SignatureEventKind.COLLISION


def test_a_severe_braking_delay_fails_and_lengthens_the_brake_response() -> None:
    _, evaluation, signature = judged("emergency_braking", "braking_response_delay_severe")
    assert evaluation.verdict is Verdict.FAIL
    metrics = evaluation.metrics
    assert metrics is not None
    assert metrics.collision_time_s == pytest.approx(9.55)
    assert metrics.max_brake_response_time.value == pytest.approx(1.8)
    assert [r.first_violation_time_s for r in evaluation.requirement_results] == [
        pytest.approx(9.55),
        pytest.approx(8.0),
        pytest.approx(9.4),
    ]
    assert signature is not None and signature.affected_actor_id == "lead"


@pytest.mark.parametrize(
    ("scenario", "fault"),
    [
        ("emergency_braking", "braking_response_delay"),
        ("emergency_braking", "distance_observation_bias"),
        ("emergency_braking", "relative_velocity_observation_delay"),
        ("stop_and_go", "distance_observation_bias_conservative"),
    ],
)
def test_an_active_fault_is_not_a_failure(scenario: str, fault: str) -> None:
    _, evaluation, signature = judged(scenario, fault)
    assert evaluation.verdict is Verdict.PASS
    assert signature is None


def test_a_mild_bias_fails_on_clearance_without_a_collision() -> None:
    _, evaluation, signature = judged("stop_and_go", "distance_observation_bias_mild")
    assert evaluation.verdict is Verdict.FAIL
    metrics = evaluation.metrics
    assert metrics is not None
    assert not metrics.collision
    assert metrics.min_distance.value == pytest.approx(0.96, abs=0.005)
    assert signature is not None
    assert signature.failure_mode is FailureMode.DISTANCE_VIOLATION
    assert signature.violated_requirement_ids == ("SR-003",)


def test_the_extended_set_finds_a_slow_brake_response_the_scenario_does_not_require() -> None:
    _, own, _ = judged("cut_in", "braking_response_delay")
    _, wide, signature = judged("cut_in", "braking_response_delay", extended=True)
    assert own.verdict is Verdict.PASS
    assert wide.verdict is Verdict.FAIL
    assert signature is not None
    assert signature.failure_mode is FailureMode.BRAKE_RESPONSE_VIOLATION
    assert signature.violated_requirement_ids == ("SR-005",)
    assert wide.metrics is not None
    assert wide.metrics.max_brake_response_time.value == pytest.approx(1.2)


@pytest.mark.parametrize(
    "scenario", ["emergency_braking", "cut_in", "stop_and_go", "cut_in_traffic"]
)
def test_nominal_sample_scenarios_pass_both_requirement_sets(scenario: str) -> None:
    for extended in (False, True):
        _, evaluation, _ = judged(scenario, extended=extended)
        assert evaluation.verdict is Verdict.PASS, (scenario, extended)
        assert all(r.status is RequirementStatus.SATISFIED for r in evaluation.requirement_results)
        assert evaluation.metrics is not None
        assert evaluation.metrics.max_jerk.status is MetricStatus.VALID


def test_evaluation_is_deterministic() -> None:
    run = recorded_run("emergency_braking", "braking_response_delay_severe")
    first = evaluate_run(run.scenario, run.result, run.outcome.trace, run.outcome.signals)
    second = evaluate_run(run.scenario, run.result, run.outcome.trace, run.outcome.signals)
    assert first == second


def test_the_failure_signature_holds_no_true_distance_or_speed() -> None:
    table, _, signature = judged("emergency_braking", "braking_response_delay_severe")
    assert signature is not None
    text = json.dumps(signature.model_dump(mode="json"))
    for word in ("distance_m", "relative", "ttc_s", "headway_s", "clearance", "fault", "value"):
        assert word not in text, word
    run = recorded_run("emergency_braking", "braking_response_delay_severe")
    public_speeds = {sample.ego.speed_mps for sample in run.result.samples}
    assert signature.ego_speed_at_violation_mps in public_speeds
    true_distances = {row.true_distance_m for row in table.rows if row.true_distance_m}
    floats = {signature.ego_speed_at_violation_mps, signature.peak_deceleration_mps2}
    assert not floats & true_distances


def test_the_signature_rejects_records_of_different_runs() -> None:
    table, evaluation, _ = judged("cut_in_close")
    other = recorded_run("emergency_braking").result.model_copy(
        update={
            "metadata": recorded_run("emergency_braking").result.metadata.model_copy(
                update={"run_id": "run-z"}
            )
        }
    )
    with pytest.raises(ValueError, match="different runs"):
        failure_signature(evaluation, table, other)
