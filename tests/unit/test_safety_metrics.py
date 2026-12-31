"""Analytic tests of every safety metric on hand-made series.

Each expected value is worked out by hand in the test. Samples are 0.1 s apart unless
stated otherwise. Settings are the defaults (eval_v1): minimum closing speed 0.1 m/s,
critical TTC 1.5 s, headway minimum speed 1.0 m/s, braking stimulus 2.0 m/s^2, brake
response 0.5 m/s^2.
"""

import pytest

from autotrace_ai.ground_truth import MetricStatus
from autotrace_ai.safety.metrics import (
    brake_responses,
    collision,
    compute_metrics,
    jerk_series,
    max_brake_response_time,
    max_deceleration,
    max_jerk,
    min_distance,
    min_time_headway,
    min_time_to_collision,
    time_below_critical_ttc,
    time_headway_series,
    time_to_collision_series,
)
from autotrace_ai.schemas import SafetyEvaluationConfig
from tests.safety_series import make_series

CONFIG = SafetyEvaluationConfig()


# --- minimum clearance ---------------------------------------------------------------


def test_min_distance_is_the_smallest_clearance_with_its_time_and_target() -> None:
    series = make_series(ego_speed=[10.0] * 3, distance=[10.0, 8.0, 9.0], target_speed=[10.0] * 3)
    value = min_distance(series)
    assert (value.status, value.value, value.time_s, value.actor_id) == (
        MetricStatus.VALID,
        8.0,
        0.1,
        "lead",
    )


def test_min_distance_keeps_a_negative_overlap() -> None:
    series = make_series(ego_speed=[10.0] * 2, distance=[1.0, -0.2], target_speed=[0.0] * 2)
    assert min_distance(series).value == -0.2


def test_min_distance_without_any_target_is_not_applicable() -> None:
    value = min_distance(make_series(ego_speed=[10.0] * 3))
    assert value.status is MetricStatus.NOT_APPLICABLE
    assert value.value is None
    assert "no vehicle" in value.note


# --- time-to-collision ----------------------------------------------------------------


def test_ttc_is_clearance_over_closing_speed() -> None:
    # Ego 20 m/s, target 10 m/s: closing at 10 m/s. Clearances 20, 19, 18 m.
    series = make_series(ego_speed=[20.0] * 3, distance=[20.0, 19.0, 18.0], target_speed=[10.0] * 3)
    assert time_to_collision_series(series, CONFIG) == pytest.approx((2.0, 1.9, 1.8))
    value = min_time_to_collision(series, CONFIG)
    assert value.value == pytest.approx(1.8)
    assert value.time_s == pytest.approx(0.2)


def test_ttc_to_a_stationary_target_uses_the_ego_speed() -> None:
    series = make_series(ego_speed=[10.0] * 2, distance=[30.0, 29.0], target_speed=[0.0] * 2)
    assert time_to_collision_series(series, CONFIG) == pytest.approx((3.0, 2.9))


@pytest.mark.parametrize(
    ("ego_speed", "target_speed"),
    [
        (10.0, 15.0),  # target pulls away
        (10.0, 10.0),  # equal speeds: gap constant
        (0.0, 0.0),  # both standing
        (10.1, 10.0),  # closing at exactly the minimum closing speed (strictly greater needed)
    ],
)
def test_ttc_is_undefined_when_not_closing(ego_speed: float, target_speed: float) -> None:
    series = make_series(
        ego_speed=[ego_speed] * 3, distance=[20.0] * 3, target_speed=[target_speed] * 3
    )
    assert time_to_collision_series(series, CONFIG) == (None, None, None)
    value = min_time_to_collision(series, CONFIG)
    assert value.status is MetricStatus.NOT_APPLICABLE
    assert value.value is None


def test_ttc_just_above_the_minimum_closing_speed_is_defined() -> None:
    series = make_series(ego_speed=[10.2] * 2, distance=[10.0] * 2, target_speed=[10.0] * 2)
    assert time_to_collision_series(series, CONFIG)[0] == pytest.approx(50.0)


def test_ttc_is_zero_when_footprints_overlap_even_if_not_closing() -> None:
    series = make_series(ego_speed=[5.0] * 2, distance=[0.5, -0.1], target_speed=[8.0] * 2)
    assert time_to_collision_series(series, CONFIG) == (None, 0.0)


def test_ttc_without_a_vehicle_in_the_path_is_undefined() -> None:
    # A vehicle beside the ego in another lane is not a target (see the geometry tests).
    series = make_series(ego_speed=[30.0] * 3)
    assert min_time_to_collision(series, CONFIG).status is MetricStatus.NOT_APPLICABLE


def test_ttc_follows_the_target_when_it_changes() -> None:
    series = make_series(
        ego_speed=[20.0] * 3,
        distance=[40.0, 10.0, 9.0],
        target_speed=[20.0, 15.0, 15.0],
        target=["lead", "cutter", "cutter"],
    )
    value = min_time_to_collision(series, CONFIG)
    assert value.value == pytest.approx(1.8)  # 9 m / 5 m/s
    assert value.actor_id == "cutter"


# --- time headway ---------------------------------------------------------------------


def test_time_headway_is_clearance_over_ego_speed() -> None:
    series = make_series(ego_speed=[18.0, 20.0], distance=[36.0, 30.0], target_speed=[0.0] * 2)
    assert time_headway_series(series, CONFIG) == pytest.approx((2.0, 1.5))
    assert min_time_headway(series, CONFIG).value == pytest.approx(1.5)


def test_time_headway_is_undefined_below_the_minimum_speed() -> None:
    series = make_series(ego_speed=[0.5, 0.99], distance=[5.0, 5.0], target_speed=[0.0] * 2)
    assert time_headway_series(series, CONFIG) == (None, None)
    assert min_time_headway(series, CONFIG).status is MetricStatus.NOT_APPLICABLE


def test_time_headway_of_an_overlap_is_zero() -> None:
    series = make_series(ego_speed=[10.0, 10.0], distance=[2.0, -0.5], target_speed=[0.0] * 2)
    assert time_headway_series(series, CONFIG) == pytest.approx((0.2, 0.0))


# --- deceleration and jerk ------------------------------------------------------------


def test_max_deceleration_is_the_largest_braking_magnitude() -> None:
    series = make_series(ego_speed=[10.0] * 4, ego_acc=[0.0, -2.0, -5.0, -3.0])
    value = max_deceleration(series)
    assert value.value == 5.0
    assert value.time_s == pytest.approx(0.2)


def test_max_deceleration_without_braking_is_zero() -> None:
    series = make_series(ego_speed=[10.0] * 3, ego_acc=[0.0, 1.0, 2.0])
    assert max_deceleration(series).value == 0.0


def test_jerk_is_the_change_of_acceleration_per_second() -> None:
    # a = 0, 1, 2, 4 m/s^2 at 0.1 s spacing: j_2 = 1 / 0.1 = 10, j_3 = 2 / 0.1 = 20.
    series = make_series(ego_speed=[10.0] * 4, ego_acc=[0.0, 1.0, 2.0, 4.0])
    jerk = jerk_series(series)
    assert jerk[:2] == (None, None)
    assert jerk[2:] == pytest.approx((10.0, 20.0))
    value = max_jerk(series)
    assert value.value == pytest.approx(20.0)
    assert value.time_s == pytest.approx(0.3)


def test_jerk_ignores_the_conventional_initial_acceleration() -> None:
    # a_0 = 0 is a convention, so the jump to 5 m/s^2 at step 1 is not a jerk.
    series = make_series(ego_speed=[10.0] * 3, ego_acc=[0.0, 5.0, 5.0])
    assert max_jerk(series).value == 0.0


def test_jerk_magnitude_covers_braking_onsets() -> None:
    series = make_series(ego_speed=[10.0] * 3, ego_acc=[0.0, 0.0, -8.0])
    assert max_jerk(series).value == pytest.approx(80.0)


def test_jerk_over_a_shortened_last_interval_uses_the_interval_centres() -> None:
    # The collision ends the run 0.05 s after the previous sample. Mean accelerations of
    # the last two intervals are 0.075 s apart: j = -4 / 0.075.
    series = make_series(
        ego_speed=[10.0] * 4,
        ego_acc=[0.0, 0.0, 0.0, -4.0],
        times=[0.0, 0.1, 0.2, 0.25],
        collision_at_end=True,
        distance=[5.0, 4.0, 3.0, 2.5],
        target_speed=[0.0] * 4,
    )
    assert max_jerk(series).value == pytest.approx(4.0 / 0.075)


def test_jerk_needs_three_samples() -> None:
    value = max_jerk(make_series(ego_speed=[10.0] * 2, ego_acc=[0.0, 1.0]))
    assert value.status is MetricStatus.INVALID
    assert "at least 3 samples" in value.note


# --- time below the critical TTC ------------------------------------------------------


def test_time_below_critical_ttc_sums_the_intervals_of_samples_below() -> None:
    # Ego 10 m/s towards a standing target: TTC = d / 10 = 3, 1, 1, 3, 1 s. Samples 1 and
    # 2 are below 1.5 s and each holds for 0.1 s; the last sample has no interval.
    series = make_series(
        ego_speed=[10.0] * 5, distance=[30.0, 10.0, 10.0, 30.0, 10.0], target_speed=[0.0] * 5
    )
    value = time_below_critical_ttc(series, CONFIG)
    assert value.status is MetricStatus.VALID
    assert value.value == pytest.approx(0.2)


def test_ttc_exactly_at_the_critical_value_is_not_below() -> None:
    series = make_series(ego_speed=[10.0] * 3, distance=[15.0] * 3, target_speed=[0.0] * 3)
    assert time_below_critical_ttc(series, CONFIG).value == 0.0


def test_time_below_critical_ttc_without_conflict_is_zero() -> None:
    assert time_below_critical_ttc(make_series(ego_speed=[10.0] * 3), CONFIG).value == 0.0


# --- brake response time --------------------------------------------------------------


def test_brake_response_is_measured_from_the_target_braking_onset() -> None:
    # The target brakes at 4 m/s^2 from sample 2 (0.2 s); the ego first reaches 0.5 m/s^2
    # of deceleration at sample 5 (0.5 s): 0.3 s.
    series = make_series(
        ego_speed=[20.0] * 6,
        ego_acc=[0.0, 0.0, 0.0, 0.0, -0.2, -0.6],
        distance=[30.0] * 6,
        target_speed=[20.0] * 6,
        target_acc=[0.0, 0.0, -4.0, -4.0, -4.0, -4.0],
    )
    value = max_brake_response_time(series, CONFIG)
    assert value.status is MetricStatus.VALID
    assert value.value == pytest.approx(0.3)
    assert value.time_s == pytest.approx(0.2)
    assert value.actor_id == "lead"


def test_brake_response_is_zero_if_the_ego_already_brakes() -> None:
    series = make_series(
        ego_speed=[20.0] * 3,
        ego_acc=[0.0, -1.0, -1.0],
        distance=[30.0] * 3,
        target_speed=[20.0] * 3,
        target_acc=[0.0, -3.0, -3.0],
    )
    assert max_brake_response_time(series, CONFIG).value == 0.0


def test_thresholds_are_inclusive() -> None:
    # Target deceleration exactly 2.0 m/s^2 is a stimulus; ego exactly 0.5 m/s^2 a response.
    series = make_series(
        ego_speed=[20.0] * 3,
        ego_acc=[0.0, 0.0, -0.5],
        distance=[30.0] * 3,
        target_speed=[20.0] * 3,
        target_acc=[0.0, -2.0, -2.0],
    )
    assert max_brake_response_time(series, CONFIG).value == pytest.approx(0.1)


def test_brake_response_without_response_is_a_lower_bound() -> None:
    series = make_series(
        ego_speed=[20.0] * 6,
        distance=[30.0] * 6,
        target_speed=[20.0] * 6,
        target_acc=[0.0, 0.0, -4.0, -4.0, -4.0, -4.0],
    )
    value = max_brake_response_time(series, CONFIG)
    assert value.status is MetricStatus.LOWER_BOUND
    assert value.value == pytest.approx(0.3)  # from 0.2 s to the end at 0.5 s
    assert "no response" in value.note


def test_a_cut_in_while_closing_is_a_stimulus() -> None:
    # A vehicle enters the path at 0.2 s, 5 m/s slower than the ego; braking at 0.4 s.
    series = make_series(
        ego_speed=[20.0] * 5,
        ego_acc=[0.0, 0.0, 0.0, 0.0, -1.0],
        distance=[0.0, 0.0, 15.0, 14.5, 14.0],
        target_speed=[15.0] * 5,
        target=[None, None, "cutter", "cutter", "cutter"],
    )
    responses = brake_responses(series, CONFIG)
    assert len(responses) == 1
    assert responses[0].stimulus_time_s == pytest.approx(0.2)
    assert responses[0].actor_id == "cutter"
    assert responses[0].duration_s == pytest.approx(0.2)


def test_a_new_target_that_is_not_closing_is_no_stimulus() -> None:
    series = make_series(
        ego_speed=[20.0] * 3,
        distance=[0.0, 15.0, 15.5],
        target_speed=[25.0] * 3,
        target=[None, "cutter", "cutter"],
    )
    value = max_brake_response_time(series, CONFIG)
    assert value.status is MetricStatus.NOT_APPLICABLE


def test_the_worst_of_several_responses_is_reported() -> None:
    # Stimulus 1 at 0.1 s, answered at 0.2 s (0.1 s). Stimulus 2 at 0.5 s, answered at
    # 0.8 s (0.3 s).
    series = make_series(
        ego_speed=[20.0] * 9,
        ego_acc=[0.0, 0.0, -1.0, 0.0, 0.0, 0.0, 0.0, 0.0, -1.0],
        distance=[30.0] * 9,
        target_speed=[20.0] * 9,
        target_acc=[0.0, -3.0, -3.0, 0.0, 0.0, -3.0, -3.0, -3.0, -3.0],
    )
    durations = [r.duration_s for r in brake_responses(series, CONFIG)]
    assert durations == [pytest.approx(0.1), pytest.approx(0.3)]
    value = max_brake_response_time(series, CONFIG)
    assert (value.value, value.time_s) == pytest.approx((0.3, 0.5))


# --- collision and invalid input ------------------------------------------------------


def test_collision_comes_from_the_last_sample() -> None:
    series = make_series(
        ego_speed=[10.0] * 3,
        distance=[1.0, 0.5, 0.0],
        target_speed=[0.0] * 3,
        collision_at_end=True,
    )
    collided, time_s, partner = collision(series)
    assert (collided, partner) == (True, "lead")
    assert time_s == pytest.approx(0.2)
    assert collision(make_series(ego_speed=[10.0] * 3)) == (False, None, None)


def test_every_metric_is_invalid_on_invalid_data() -> None:
    series = make_series(ego_speed=[10.0, None, 10.0])
    for value in (
        min_distance(series),
        min_time_to_collision(series, CONFIG),
        min_time_headway(series, CONFIG),
        max_brake_response_time(series, CONFIG),
        max_deceleration(series),
        max_jerk(series),
        time_below_critical_ttc(series, CONFIG),
    ):
        assert value.status is MetricStatus.INVALID
        assert value.value is None
        assert "ego speed" in value.note
    with pytest.raises(ValueError, match="cannot compute metrics"):
        compute_metrics(series, CONFIG)


def test_settings_change_the_metrics() -> None:
    series = make_series(ego_speed=[10.0] * 3, distance=[15.0] * 3, target_speed=[0.0] * 3)
    stricter = SafetyEvaluationConfig(name="strict", critical_ttc_s=2.0)
    assert time_below_critical_ttc(series, stricter).value == pytest.approx(0.2)
    slow = SafetyEvaluationConfig(name="slow", headway_min_speed_mps=6.0)
    crawling = make_series(ego_speed=[5.0] * 3, distance=[15.0] * 3, target_speed=[0.0] * 3)
    assert min_time_headway(crawling, CONFIG).value == pytest.approx(3.0)
    assert min_time_headway(crawling, slow).status is MetricStatus.NOT_APPLICABLE
