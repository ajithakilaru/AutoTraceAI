"""Analytic tests of judging requirements: limits, violation times and statuses."""

import pytest

from autotrace_ai.ground_truth import RequirementStatus, SafetyMetricResult
from autotrace_ai.safety.metrics import compute_metrics
from autotrace_ai.safety.requirements import first_violation, judge
from autotrace_ai.safety.series import SafetySeries
from autotrace_ai.schemas import (
    RequirementSet,
    SafetyEvaluationConfig,
    SafetyMetric,
    SafetyRequirement,
)
from tests.safety_series import make_series

CONFIG = SafetyEvaluationConfig()
UNITS = {
    SafetyMetric.MIN_DISTANCE: "m",
    SafetyMetric.MIN_TIME_TO_COLLISION: "s",
    SafetyMetric.MIN_TIME_HEADWAY: "s",
    SafetyMetric.MAX_BRAKE_RESPONSE_TIME: "s",
    SafetyMetric.MAX_DECELERATION: "m/s^2",
    SafetyMetric.MAX_JERK: "m/s^3",
    SafetyMetric.MAX_TIME_BELOW_CRITICAL_TTC: "s",
}


def requirement(metric: SafetyMetric, threshold: float | None = None) -> SafetyRequirement:
    unit = UNITS.get(metric)
    return SafetyRequirement.model_validate(
        {
            "requirement_id": "SR-010",
            "description": "test",
            "metric": metric,
            "threshold": threshold,
            "unit": unit,
        }
    )


def outcome(series: SafetySeries, metric: SafetyMetric, threshold: float) -> SafetyMetricResult:
    return judge(requirement(metric, threshold), series, compute_metrics(series, CONFIG), CONFIG)


def test_a_minimum_exactly_at_the_limit_is_satisfied() -> None:
    series = make_series(ego_speed=[10.0] * 3, distance=[3.0, 2.0, 2.5], target_speed=[10.0] * 3)
    assert outcome(series, SafetyMetric.MIN_DISTANCE, 2.0).status is RequirementStatus.SATISFIED
    violated = outcome(series, SafetyMetric.MIN_DISTANCE, 2.01)
    assert violated.status is RequirementStatus.VIOLATED
    assert violated.first_violation_time_s == pytest.approx(0.1)
    assert violated.actor_id == "lead"
    assert violated.value == 2.0
    assert violated.threshold == 2.01


def test_a_maximum_exactly_at_the_limit_is_satisfied() -> None:
    series = make_series(ego_speed=[10.0] * 3, ego_acc=[0.0, -9.0, -3.0])
    assert outcome(series, SafetyMetric.MAX_DECELERATION, 9.0).status is (
        RequirementStatus.SATISFIED
    )
    violated = outcome(series, SafetyMetric.MAX_DECELERATION, 8.99)
    assert violated.first_violation_time_s == pytest.approx(0.1)
    assert violated.actor_id is None


def test_jerk_violation_time_is_the_sample_of_the_jump() -> None:
    series = make_series(ego_speed=[10.0] * 4, ego_acc=[0.0, 0.0, 0.0, -8.0])
    violated = outcome(series, SafetyMetric.MAX_JERK, 50.0)
    assert violated.status is RequirementStatus.VIOLATED
    assert violated.first_violation_time_s == pytest.approx(0.3)


def test_ttc_violation_names_the_target() -> None:
    series = make_series(
        ego_speed=[20.0] * 3,
        distance=[40.0, 20.0, 10.0],
        target_speed=[10.0] * 3,
        target=["lead", "cutter", "cutter"],
    )
    violated = outcome(series, SafetyMetric.MIN_TIME_TO_COLLISION, 1.5)
    assert violated.first_violation_time_s == pytest.approx(0.2)  # TTC 1.0 s
    assert violated.actor_id == "cutter"


def test_critical_exposure_is_violated_when_the_accumulated_time_passes_the_limit() -> None:
    # TTC below 1.5 s at samples 1, 2 and 4: intervals [0.1, 0.2), [0.2, 0.3), [0.4, 0.5).
    series = make_series(
        ego_speed=[10.0] * 6,
        distance=[30.0, 10.0, 10.0, 30.0, 10.0, 30.0],
        target_speed=[0.0] * 6,
    )
    # 0.15 s are used up halfway through the second interval.
    halfway = first_violation(SafetyMetric.MAX_TIME_BELOW_CRITICAL_TTC, 0.15, series, CONFIG)
    assert halfway is not None
    assert halfway[0] == pytest.approx(0.25)
    # 0.2 s are used up exactly at 0.3 s; the limit is passed only when exposure resumes.
    resumed = first_violation(SafetyMetric.MAX_TIME_BELOW_CRITICAL_TTC, 0.2, series, CONFIG)
    assert resumed is not None
    assert resumed[0] == pytest.approx(0.4)
    assert outcome(series, SafetyMetric.MAX_TIME_BELOW_CRITICAL_TTC, 0.3).status is (
        RequirementStatus.SATISFIED
    )


def test_brake_response_is_violated_when_the_allowed_time_runs_out() -> None:
    # Stimulus at 0.2 s, response at 1.5 s: 1.3 s. With a 1.0 s limit, violated at 1.2 s.
    count = 16
    series = make_series(
        ego_speed=[20.0] * count,
        ego_acc=[0.0] * 15 + [-1.0],
        distance=[50.0] * count,
        target_speed=[20.0] * count,
        target_acc=[0.0, 0.0] + [-3.0] * 14,
    )
    violated = outcome(series, SafetyMetric.MAX_BRAKE_RESPONSE_TIME, 1.0)
    assert violated.value == pytest.approx(1.3)
    assert violated.first_violation_time_s == pytest.approx(1.2)
    assert violated.actor_id == "lead"
    assert outcome(series, SafetyMetric.MAX_BRAKE_RESPONSE_TIME, 1.3).status is (
        RequirementStatus.SATISFIED
    )


def test_not_applicable_satisfies_the_requirement_and_says_so() -> None:
    series = make_series(ego_speed=[10.0] * 3)
    result = outcome(series, SafetyMetric.MIN_TIME_HEADWAY, 1.0)
    assert result.status is RequirementStatus.SATISFIED
    assert result.value is None
    assert result.note.startswith("not applicable: no vehicle was ahead")


def test_no_collision_is_judged_from_the_collision_flag() -> None:
    series = make_series(
        ego_speed=[10.0] * 3,
        distance=[1.0, 0.5, 0.0],
        target_speed=[0.0] * 3,
        collision_at_end=True,
        partner="lead",
    )
    metrics = compute_metrics(series, CONFIG)
    result = judge(requirement(SafetyMetric.NO_COLLISION), series, metrics, CONFIG)
    assert result.status is RequirementStatus.VIOLATED
    assert result.first_violation_time_s == pytest.approx(0.2)
    assert result.actor_id == "lead"
    with pytest.raises(ValueError, match="no threshold"):
        first_violation(SafetyMetric.NO_COLLISION, 1.0, series, CONFIG)


@pytest.mark.parametrize(
    ("metric", "unit", "threshold"),
    [
        ("max_deceleration", "s", 5.0),  # wrong unit
        ("max_jerk", "m/s^3", 600.0),  # above the largest accepted limit
        ("max_brake_response_time", None, None),  # threshold required
        ("max_time_below_critical_ttc", "s", 0.0),  # limits are positive
    ],
)
def test_invalid_new_requirements_are_rejected(
    metric: str, unit: str | None, threshold: float | None
) -> None:
    with pytest.raises(ValueError):
        SafetyRequirement.model_validate(
            {
                "requirement_id": "SR-010",
                "description": "test",
                "metric": metric,
                "threshold": threshold,
                "unit": unit,
            }
        )


def test_upper_and_lower_limits() -> None:
    assert SafetyMetric.MAX_JERK.is_upper_limit
    assert not SafetyMetric.MIN_DISTANCE.is_upper_limit
    assert not SafetyMetric.NO_COLLISION.is_upper_limit


def test_requirement_set_is_sorted_and_unique() -> None:
    first = requirement(SafetyMetric.MIN_DISTANCE, 2.0).model_copy(
        update={"requirement_id": "SR-002"}
    )
    second = requirement(SafetyMetric.MAX_JERK, 20.0).model_copy(
        update={"requirement_id": "SR-001"}
    )
    ordered = RequirementSet(name="test", requirements=(first, second))
    assert [r.requirement_id for r in ordered.requirements] == ["SR-001", "SR-002"]
    with pytest.raises(ValueError, match="unique"):
        RequirementSet(name="test", requirements=(first, first))
