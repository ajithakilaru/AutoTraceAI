"""Correctness of the restricted features on hand-built signals, and the feature registry."""

import math
import re

import numpy as np
import pytest

from autotrace_ai.ground_truth.faults import FaultType
from autotrace_ai.ml.events import AnchorEvent
from autotrace_ai.ml.features import (
    FEATURES,
    Availability,
    FeatureConfig,
    FeatureSet,
    feature_names,
    jerk,
    relative_speed_lag,
    restricted_features,
    time_to_collision,
)
from tests.ml_helpers import make_signals

CONFIG = FeatureConfig()


def features(**kwargs: object) -> dict[str, float]:
    anchor = kwargs.pop("anchor", None)
    signals = make_signals(**kwargs)  # type: ignore[arg-type]
    return restricted_features(signals, anchor, 0.1, CONFIG)  # type: ignore[arg-type]


def test_every_restricted_feature_is_returned_in_registry_order() -> None:
    values = features()
    assert list(values) == list(feature_names(FeatureSet.RESTRICTED))
    assert all(isinstance(value, float) for value in values.values())


def test_time_to_collision_follows_the_oracle_definition() -> None:
    gap = np.array([20.0, 10.0, 0.0, 10.0, np.nan])
    speed = np.array([-5.0, -5.0, -5.0, -0.05, -5.0])
    ttc = time_to_collision(gap, speed, 0.1)
    assert ttc[:3].tolist() == [4.0, 2.0, 0.0]
    assert math.isnan(ttc[3])  # closing slower than the minimum closing speed
    assert math.isnan(ttc[4])  # no lead


def test_observed_safety_surrogates() -> None:
    n = 10
    gap = [20.0 - 2.0 * k for k in range(n)]  # 20 .. 2 m
    values = features(n=n, distance=gap, relative_speed=-4.0, speed=[0.5] + [10.0] * (n - 1))
    assert values["obs_min_ttc_s"] == pytest.approx(2.0 / 4.0)
    assert values["obs_min_distance_m"] == 2.0
    # The first sample is slower than the headway minimum speed and is skipped.
    assert values["obs_min_time_headway_s"] == pytest.approx(0.2)
    # TTC below 1.5 s at gaps 4 and 2 m (1.0 s and 0.5 s); the last sample lasts 0 s.
    assert values["obs_critical_ttc_duration_s"] == pytest.approx(0.1)


def test_surrogates_are_nan_without_a_lead() -> None:
    values = features(distance=None)
    for name in ("obs_min_ttc_s", "obs_min_distance_m", "obs_min_time_headway_s"):
        assert math.isnan(values[name])
    assert values["obs_critical_ttc_duration_s"] == 0.0
    assert values["lead_detected_fraction"] == 0.0
    assert math.isnan(values["distance_rate_residual_rms_mps"])


def test_jerk_uses_the_oracle_definition() -> None:
    t = np.array([0.0, 0.1, 0.2, 0.3])
    a = np.array([0.0, 1.0, 3.0, 3.0])
    values = jerk(t, a)
    assert math.isnan(values[0]) and math.isnan(values[1])
    assert values[2:].tolist() == pytest.approx([20.0, 0.0])


def test_speed_features() -> None:
    values = features(n=5, speed=[10.0, 12.0, 6.0, 8.0, 7.0])
    assert values["ego_speed_mean_mps"] == pytest.approx(8.6)
    assert values["ego_speed_drop_mps"] == pytest.approx(6.0)
    assert values["ego_speed_std_mps"] == pytest.approx(float(np.std([10, 12, 6, 8, 7])))


def test_a_consistent_observation_has_no_distance_rate_residual() -> None:
    n = 30
    values = features(n=n, distance=[50.0 - 0.5 * k for k in range(n)], relative_speed=-5.0)
    assert values["distance_rate_residual_max_abs_mps"] == pytest.approx(0.0, abs=1e-9)


def test_a_distance_jump_shows_as_one_large_residual() -> None:
    n = 30
    gap = [50.0 - 0.5 * k + (5.0 if k >= 10 else 0.0) for k in range(n)]
    values = features(n=n, distance=gap, relative_speed=-5.0)
    assert values["distance_rate_residual_max_abs_mps"] == pytest.approx(50.0)
    assert values["distance_rate_residual_median_abs_mps"] == pytest.approx(0.0, abs=1e-9)


def test_the_relative_speed_lag_is_recovered() -> None:
    period, n, delay_steps = 0.1, 200, 7
    t = np.arange(n) * period
    true_speed = -3.0 * np.sin(t)  # varying relative speed
    gap = 40.0 + np.concatenate([[0.0], np.cumsum((true_speed[1:] + true_speed[:-1]) / 2 * period)])
    delayed = np.concatenate([np.full(delay_steps, true_speed[0]), true_speed[:-delay_steps]])
    signals = make_signals(n=n, distance=gap.tolist(), relative_speed=delayed.tolist())
    values = restricted_features(signals, None, period, CONFIG)
    assert values["relative_speed_lag_s"] == pytest.approx(0.7)
    undelayed = make_signals(n=n, distance=gap.tolist(), relative_speed=true_speed.tolist())
    assert restricted_features(undelayed, None, period, CONFIG)["relative_speed_lag_s"] == 0.0


def test_the_lag_is_not_estimated_without_dynamics() -> None:
    rate = np.full(100, -5.0)
    assert math.isnan(relative_speed_lag(rate, rate.copy(), 0.1, CONFIG))


def test_command_residual_only_while_moving() -> None:
    command = [0.0, -2.0, -2.0, -2.0, 0.0]
    acceleration = [0.0, 0.0, -2.0, -2.0, -1.0]  # follows the command one step later
    values = features(n=5, command=command, acceleration=acceleration, speed=10.0)
    assert values["command_residual_rms_mps2"] == pytest.approx(0.5)  # one residual of 1 in 4
    # Standing still, the vehicle cannot follow a braking command: not evaluated.
    still = features(n=5, command=-3.0, acceleration=0.0, speed=0.0)
    assert math.isnan(still["command_residual_rms_mps2"])


def test_brake_response_delay() -> None:
    n = 20
    command = [0.0] * 5 + [-3.0] * 15
    prompt = [0.0] * 6 + [-3.0] * 14  # responds one control period later
    late = [0.0] * 12 + [-3.0] * 8  # responds 0.7 s after the command
    assert features(n=n, command=command, acceleration=prompt)["brake_response_delay_s"] == (
        pytest.approx(0.1)
    )
    values = features(n=n, command=command, acceleration=late)
    assert values["brake_response_delay_s"] == pytest.approx(0.7)
    assert values["brake_command_residual_rms_mps2"] > 0.0
    censored = features(n=n, command=command, acceleration=0.0)
    assert censored["brake_response_delay_s"] == pytest.approx(1.9 - 0.5)
    assert censored["brake_response_censored_count"] == 1.0
    assert math.isnan(features(n=n)["brake_response_delay_s"])


def test_controller_features() -> None:
    state = ["free_driving"] * 2 + ["following"] * 4 + ["emergency_braking"] * 2 + ["stopped"] * 2
    aeb = [False] * 6 + [True] * 2 + [False] * 2
    values = features(n=10, state=state, aeb=aeb)
    assert values["state_transition_count"] == 3.0
    assert values["aeb_activation_count"] == 1.0
    assert values["aeb_active_duration_s"] == pytest.approx(0.2)
    assert values["following_fraction"] == pytest.approx(0.4)
    assert values["standstill_duration_s"] == pytest.approx(0.1)  # last sample lasts 0 s
    assert math.isnan(features(n=10, state="")["state_transition_count"])


def test_event_aligned_features() -> None:
    n = 40
    command = [0.0] * 13 + [-4.0] * 27  # braking command 0.3 s after the anchor at 1.0 s
    acceleration = [0.0] * 14 + [-4.0] * 26
    speed = [20.0] * 10 + [20.0 - 0.4 * k for k in range(30)]
    anchor = AnchorEvent(1.0, "lead", "braking")
    values = features(n=n, command=command, acceleration=acceleration, speed=speed, anchor=anchor)
    assert values["event_brake_command_onset_s"] == pytest.approx(0.3)
    assert values["event_deceleration_onset_s"] == pytest.approx(0.4)
    assert values["event_speed_drop_mps"] == pytest.approx(0.4 * 29)
    assert values["event_max_deceleration_mps2"] == 4.0
    no_anchor = features(n=n, command=command)
    assert all(math.isnan(no_anchor[name]) for name in no_anchor if name.startswith("event_"))


# The registry.

SUFFIX_UNITS = {
    "_s": "s",
    "_m": "m",
    "_mps": "m/s",
    "_mps2": "m/s²",
    "_mps3": "m/s³",
    "_count": "1",
    "_fraction": "1",
}


@pytest.mark.parametrize("spec", FEATURES, ids=lambda spec: spec.name)
def test_feature_names_carry_their_unit(spec: object) -> None:
    name, unit = spec.name, spec.unit  # type: ignore[attr-defined]
    suffix = re.search(r"_(s|m|mps|mps2|mps3|count|fraction)$", name)
    assert suffix, f"{name} has no unit suffix"
    assert SUFFIX_UNITS[suffix.group(0)] == unit


def test_feature_names_are_unique_and_documented() -> None:
    names = [spec.name for spec in FEATURES]
    assert len(names) == len(set(names))
    for spec in FEATURES:
        assert spec.definition and spec.interpretation and spec.missing and spec.family


def test_restricted_features_are_available_without_true_state() -> None:
    for spec in FEATURES:
        if spec.feature_set is FeatureSet.RESTRICTED:
            assert spec.availability is not Availability.SIMULATION_ONLY, spec.name
        else:
            assert spec.availability is Availability.SIMULATION_ONLY, spec.name


LABEL_WORDS = ("fault", "bias", "inject", "intervention", "restor", "repair", "label", "verdict")


def test_no_feature_names_a_fault_or_a_label() -> None:
    fault_words = {member.value for member in FaultType} | {"f01", "f02", "f03"}
    for spec in FEATURES:
        lowered = spec.name.lower()
        assert not any(word in lowered for word in LABEL_WORDS), spec.name
        assert not any(word in lowered for word in fault_words), spec.name
