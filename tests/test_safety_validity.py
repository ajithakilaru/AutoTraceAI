"""Invalid input never passes: missing values, short traces, zero time steps, bad runs.

Covers the series checks, the evaluator's verdict rules on hand-made telemetry tables,
and ``evaluate_run`` on records of real runs that were made inconsistent on purpose.
"""

import math
from typing import Any

import pytest
from pydantic import ValidationError

from autotrace_ai.ground_truth import (
    GroundTruthTrace,
    MetricStatus,
    RequirementStatus,
    SafetyEvaluation,
    SignalTrace,
    TelemetryRow,
    TelemetryTable,
)
from autotrace_ai.safety.evaluator import SafetyEvaluator, evaluate_run
from autotrace_ai.safety.series import series_problems
from autotrace_ai.schemas import (
    SafetyRequirement,
    SimulationResult,
    TerminationReason,
    Verdict,
)
from autotrace_ai.telemetry.recording import TelemetryConsistencyError, build_telemetry
from tests.safety_runs import recorded_run
from tests.safety_series import make_series

HASH = "0" * 64

NO_COLLISION = SafetyRequirement(
    requirement_id="SR-001", description="No collision.", metric="no_collision"
)
MIN_TTC = SafetyRequirement(
    requirement_id="SR-002",
    description="TTC at least 1.5 s.",
    metric="min_time_to_collision",
    threshold=1.5,
    unit="s",
)
MAX_JERK = SafetyRequirement(
    requirement_id="SR-007",
    description="Jerk at most 10 m/s^3.",
    metric="max_jerk",
    threshold=10.0,
    unit="m/s^3",
)
MAX_BRAKE_RESPONSE = SafetyRequirement(
    requirement_id="SR-005",
    description="Brake response within 1 s.",
    metric="max_brake_response_time",
    threshold=1.0,
    unit="s",
)


def row(k: int, *, time_s: float | None = None, **fields: Any) -> TelemetryRow:
    """Return a valid row: ego at 20 m/s, no target, no lead, nothing happening."""
    values: dict[str, Any] = {
        "step_index": k,
        "time_s": round(0.1 * k, 10) if time_s is None else time_s,
        "ego_position_m": 10.0 + 2.0 * k,
        "ego_lateral_position_m": 0.0,
        "ego_lane_index": 0,
        "ego_heading_rad": 0.0,
        "ego_speed_mps": 20.0,
        "ego_acceleration_mps2": 0.0,
        "observed_lead_detected": False,
        "requested_acceleration_mps2": 0.0,
        "collision": False,
    }
    return TelemetryRow.model_validate(values | fields)


def target(distance_m: float, speed_mps: float, acceleration_mps2: float = 0.0) -> dict[str, Any]:
    return {
        "target_id": "lead",
        "target_position_m": 100.0,
        "target_lateral_position_m": 0.0,
        "target_speed_mps": speed_mps,
        "target_acceleration_mps2": acceleration_mps2,
        "true_distance_m": distance_m,
        "true_relative_velocity_mps": speed_mps - 20.0,
    }


def table(*rows: TelemetryRow) -> TelemetryTable:
    return TelemetryTable(
        run_id="run-a",
        scenario_hash=HASH,
        sampling_period_s=0.1,
        physics_time_step_s=0.05,
        rows=rows,
    )


def unchecked_table(*rows: TelemetryRow) -> TelemetryTable:
    """Return a table that skipped validation, as corrupted or foreign data could."""
    return TelemetryTable.model_construct(
        run_id="run-a",
        scenario_hash=HASH,
        sampling_period_s=0.1,
        physics_time_step_s=0.05,
        rows=rows,
        schema_version=1,
    )


def unchecked_row(k: int, **fields: Any) -> TelemetryRow:
    base = row(k).model_dump()
    return TelemetryRow.model_construct(**(base | fields))


def assert_not_judged(evaluation: SafetyEvaluation, reason: str) -> None:
    assert evaluation.verdict is Verdict.INVALID
    assert evaluation.metrics is None
    assert any(reason in text for text in evaluation.invalid_reasons), evaluation.invalid_reasons
    assert all(r.status is RequirementStatus.UNDETERMINED for r in evaluation.requirement_results)


EVALUATOR = SafetyEvaluator()
REQUIREMENTS = (NO_COLLISION, MIN_TTC)


# --- the series checks ----------------------------------------------------------------


@pytest.mark.parametrize(
    ("series_kwargs", "problem"),
    [
        ({"ego_speed": []}, "no samples"),
        ({"ego_speed": [10.0]}, "at least 2 are needed"),
        ({"ego_speed": [10.0] * 3, "times": [0.0, 0.1, 0.1]}, "zero or negative time step"),
        ({"ego_speed": [10.0] * 3, "times": [0.0, 0.1, 0.05]}, "zero or negative time step"),
        ({"ego_speed": [10.0] * 3, "times": [0.0, 0.1, 0.3]}, "irregular sampling"),
        ({"ego_speed": [10.0] * 3, "times": [0.0, 0.1, 0.15]}, "irregular sampling"),
        ({"ego_speed": [10.0] * 3, "times": [0.0, math.nan, 0.2]}, "time is not finite"),
        ({"ego_speed": [10.0] * 3, "period_s": 0.0}, "sampling period"),
        ({"ego_speed": [10.0, None, 10.0]}, "ego speed is missing"),
        ({"ego_speed": [10.0, math.nan, 10.0]}, "ego speed is missing"),
        ({"ego_speed": [10.0] * 2, "ego_acc": [0.0, math.inf]}, "ego acceleration"),
        (
            {"ego_speed": [10.0] * 2, "distance": [5.0, None], "target_speed": [0.0] * 2},
            "target values are missing",
        ),
        (
            {"ego_speed": [10.0] * 2, "distance": [5.0, 4.0], "target_speed": [0.0, None]},
            "target values are missing",
        ),
    ],
)
def test_series_problems_are_found(series_kwargs: dict[str, Any], problem: str) -> None:
    problems = series_problems(make_series(**series_kwargs))
    assert any(problem in text for text in problems), problems


def test_a_shorter_last_interval_is_accepted_only_for_a_collision() -> None:
    kwargs: dict[str, Any] = {
        "ego_speed": [10.0] * 3,
        "times": [0.0, 0.1, 0.15],
        "distance": [2.0, 1.0, 0.5],
        "target_speed": [0.0] * 3,
    }
    assert series_problems(make_series(**kwargs, collision_at_end=True)) == []
    assert series_problems(make_series(**kwargs)) != []


def test_collision_before_the_last_sample_is_a_problem() -> None:
    series = make_series(ego_speed=[10.0] * 3)
    corrupted = type(series)(**(series.__dict__ | {"collision": (False, True, False)}))
    assert "collision before the last sample" in " ".join(series_problems(corrupted))


def test_columns_of_different_length_are_a_problem() -> None:
    series = make_series(ego_speed=[10.0] * 3)
    corrupted = type(series)(**(series.__dict__ | {"ego_speed_mps": (10.0, 10.0)}))
    assert series_problems(corrupted) == ["columns have different lengths"]


# --- verdicts on telemetry tables -----------------------------------------------------


def test_a_clean_run_passes() -> None:
    evaluation = EVALUATOR.evaluate(table(*(row(k) for k in range(5))), REQUIREMENTS)
    assert evaluation.verdict is Verdict.PASS
    assert evaluation.invalid_reasons == ()
    # No vehicle ahead: TTC is not applicable, which satisfies the requirement, and says so.
    ttc = evaluation.requirement_results[1]
    assert ttc.status is RequirementStatus.SATISFIED
    assert ttc.note.startswith("not applicable")


def test_a_violation_fails_with_its_first_time() -> None:
    rows = [row(k, **target(30.0 - 2.0 * k, 10.0)) for k in range(5)]  # TTC 3.0 ... 2.2 s
    rows += [row(5, **target(14.0, 10.0)), row(6, **target(12.0, 10.0))]  # 1.4 s, 1.2 s
    evaluation = EVALUATOR.evaluate(table(*rows), REQUIREMENTS)
    assert evaluation.verdict is Verdict.FAIL
    assert evaluation.first_violation_time_s == pytest.approx(0.5)
    assert evaluation.requirement_results[1].actor_id == "lead"


def test_an_invalid_metric_makes_the_run_invalid_not_passing() -> None:
    # Two samples are enough to judge collision and TTC but not jerk.
    evaluation = EVALUATOR.evaluate(table(row(0), row(1)), (NO_COLLISION, MAX_JERK))
    assert evaluation.verdict is Verdict.INVALID
    jerk = evaluation.requirement_results[1]
    assert jerk.status is RequirementStatus.UNDETERMINED
    assert "at least 3 samples" in jerk.note
    assert evaluation.metrics is not None
    assert evaluation.metrics.max_jerk.status is MetricStatus.INVALID


def test_a_lower_bound_below_the_limit_is_undetermined() -> None:
    # The lead brakes at 0.3 s and the run ends at 0.5 s without an ego response: the
    # response time is at least 0.2 s, which does not settle a 1 s limit.
    rows = [row(k, **target(30.0, 20.0, -4.0 if k >= 3 else 0.0)) for k in range(6)]
    evaluation = EVALUATOR.evaluate(table(*rows), (NO_COLLISION, MAX_BRAKE_RESPONSE))
    assert evaluation.verdict is Verdict.INVALID
    assert evaluation.requirement_results[1].status is RequirementStatus.UNDETERMINED
    assert "lower bound" in evaluation.invalid_reasons[0]


def test_a_lower_bound_above_the_limit_is_a_violation() -> None:
    rows = [row(k, **target(30.0, 20.0, -4.0 if k >= 1 else 0.0)) for k in range(14)]
    evaluation = EVALUATOR.evaluate(table(*rows), (NO_COLLISION, MAX_BRAKE_RESPONSE))
    assert evaluation.verdict is Verdict.FAIL
    assert evaluation.first_violation_time_s == pytest.approx(1.1)  # stimulus 0.1 s + 1 s


def test_a_violation_is_a_failure_even_if_another_requirement_is_undetermined() -> None:
    rows = [row(0), row(1, collision=True, collision_actor_id="lead", time_s=0.05)]
    evaluation = EVALUATOR.evaluate(table(*rows), (NO_COLLISION, MAX_JERK))
    assert evaluation.verdict is Verdict.FAIL
    assert evaluation.invalid_reasons  # the undetermined jerk is still reported


def test_no_requirements_cannot_pass() -> None:
    evaluation = EVALUATOR.evaluate(table(*(row(k) for k in range(3))), ())
    assert evaluation.verdict is Verdict.INVALID
    assert "no safety requirement" in evaluation.invalid_reasons[0]


def test_duplicate_requirements_cannot_pass() -> None:
    evaluation = EVALUATOR.evaluate(table(*(row(k) for k in range(3))), (MIN_TTC, MIN_TTC))
    assert evaluation.verdict is Verdict.INVALID


@pytest.mark.parametrize(
    ("rows", "reason"),
    [
        ((), "no samples"),
        ((row(0),), "at least 2"),
        ((row(0), unchecked_row(1, time_s=0.0)), "zero or negative time step"),
        ((row(0), unchecked_row(1, time_s=0.3)), "irregular sampling"),
        ((row(0), unchecked_row(1, ego_speed_mps=None)), "ego speed is missing"),
        ((row(0), unchecked_row(1, ego_speed_mps=math.nan)), "ego speed is missing"),
        ((row(0), unchecked_row(1, ego_acceleration_mps2=None)), "ego acceleration"),
        (
            (row(0), unchecked_row(1, target_id="lead", true_distance_m=5.0)),
            "target values are missing",
        ),
        ((row(0), unchecked_row(1, true_distance_m=5.0)), "target values without a target"),
        (
            (row(0, collision=True), row(1), row(2)),
            "collision before the last sample",
        ),
    ],
)
def test_unjudgeable_tables_are_invalid(rows: tuple[TelemetryRow, ...], reason: str) -> None:
    assert_not_judged(EVALUATOR.evaluate(unchecked_table(*rows), REQUIREMENTS), reason)


def test_evaluation_rejects_inconsistent_verdicts() -> None:
    evaluation = EVALUATOR.evaluate(table(row(0), row(1)), (NO_COLLISION, MAX_JERK))
    data = evaluation.model_dump()
    with pytest.raises(ValidationError, match="pass requires"):
        SafetyEvaluation.model_validate(data | {"verdict": "pass", "invalid_reasons": []})
    with pytest.raises(ValidationError, match="fail exactly"):
        SafetyEvaluation.model_validate(data | {"verdict": "fail"})
    with pytest.raises(ValidationError, match="needs at least one reason"):
        SafetyEvaluation.model_validate(data | {"invalid_reasons": []})
    with pytest.raises(ValidationError, match="earliest violation"):
        SafetyEvaluation.model_validate(data | {"first_violation_time_s": 1.0})


# --- inconsistent records of real runs ------------------------------------------------


def _evaluate(
    result: SimulationResult, trace: GroundTruthTrace, signals: SignalTrace | None = None
) -> SafetyEvaluation:
    run = recorded_run("emergency_braking")
    table_, evaluation = evaluate_run(run.scenario, result, trace, signals)
    assert table_ is None
    return evaluation


def test_records_of_different_length_are_invalid() -> None:
    run = recorded_run("emergency_braking")
    short_trace = GroundTruthTrace(run_id="run-a", samples=run.outcome.trace.samples[:-1])
    assert_not_judged(_evaluate(run.result, short_trace), "different lengths")
    short_signals = SignalTrace(run_id="run-a", samples=run.outcome.signals.samples[:-1])
    assert_not_judged(_evaluate(run.result, run.outcome.trace, short_signals), "different lengths")


def test_records_of_different_runs_are_invalid() -> None:
    run = recorded_run("emergency_braking")
    other = GroundTruthTrace(run_id="run-b", samples=run.outcome.trace.samples)
    assert_not_judged(_evaluate(run.result, other), "run ids differ")


def test_a_result_of_another_scenario_is_invalid() -> None:
    run = recorded_run("emergency_braking")
    other = recorded_run("cut_in")
    _, evaluation = evaluate_run(other.scenario, run.result, run.outcome.trace)
    assert_not_judged(evaluation, "different scenario")


def test_a_truncated_run_is_invalid() -> None:
    run = recorded_run("emergency_braking")
    samples = run.outcome.trace.samples[:50]
    result = SimulationResult(
        metadata=run.result.metadata,
        samples=run.result.samples[:50],
        termination_reason=TerminationReason.COMPLETED,
    )
    assert_not_judged(
        _evaluate(result, GroundTruthTrace(run_id="run-a", samples=samples)), "truncated"
    )


def test_a_termination_reason_contradicting_the_trace_is_invalid() -> None:
    run = recorded_run("emergency_braking")
    result = SimulationResult(
        metadata=run.result.metadata,
        samples=run.result.samples,
        termination_reason=TerminationReason.COLLISION,
        collision_time_s=run.result.samples[-1].time_s,
    )
    assert_not_judged(_evaluate(result, run.outcome.trace), "contradicts")


def test_irregular_sampling_in_a_run_is_invalid() -> None:
    run = recorded_run("emergency_braking")
    samples = run.outcome.trace.samples
    shifted = [
        state.model_copy(update={"time_s": state.time_s + (0.02 if k >= 10 else 0.0)})
        for k, state in enumerate(samples)
    ]
    shifted_result = [
        sample.model_copy(update={"time_s": shifted[k].time_s})
        for k, sample in enumerate(run.result.samples)
    ]
    result = run.result.model_copy(update={"samples": tuple(shifted_result)})
    trace = GroundTruthTrace(run_id="run-a", samples=tuple(shifted))
    assert_not_judged(_evaluate(result, trace), "irregular sampling")


def test_build_telemetry_raises_with_every_problem() -> None:
    run = recorded_run("emergency_braking")
    other = GroundTruthTrace(run_id="run-b", samples=run.outcome.trace.samples)
    with pytest.raises(TelemetryConsistencyError) as caught:
        build_telemetry(recorded_run("cut_in").scenario, run.result, other)
    assert len(caught.value.problems) >= 2


def test_a_failed_simulation_is_invalid() -> None:
    run = recorded_run("emergency_braking")
    evaluation = SafetyEvaluator().invalid(
        "run-a",
        run.scenario.scenario_hash(),
        run.scenario.safety_requirements,
        ["simulation failed: HighwayEnv raised an error"],
    )
    assert_not_judged(evaluation, "simulation failed")
