"""Unit tests of the ACC/AEB controller: control laws, states, arbitration and limits.

Expected values are worked out by hand from the equations in ``docs/controllers.md``
with the v1_clean tuning: h = 1.8 s, d0 = 4 m, k_v = 0.4 /s, k_d = 0.25 /s²,
k_dv = 0.6 /s, a_max = 2, b_acc = 3.5, j_max = 2.5 m/s³ (0.25 m/s² per 0.1 s step),
AEB at TTC <= 1.5 s or a_need >= 5 m/s², b_aeb = 8 m/s², margin 2 m.
"""

import math
from typing import Any

import pytest
from pydantic import ValidationError

from autotrace_ai.control.acc import acc_request
from autotrace_ai.control.aeb import aeb_triggers, assess_collision_risk
from autotrace_ai.control.controller import AccAebController
from autotrace_ai.control.lead import LeadAccelerationEstimator, lead_input
from autotrace_ai.control.limits import limit_jerk
from autotrace_ai.interfaces.blind import DrivingController
from autotrace_ai.schemas import (
    ControllerAction,
    ControllerConfig,
    ControllerParameters,
    ControllerState,
    VehicleObservation,
    load_json,
    load_scenario,
)
from tests.conftest import REPO_ROOT, SCENARIO_DIR, SCENARIO_NAMES

V1_CLEAN = REPO_ROOT / "configs" / "controllers" / "v1_clean.json"
PERIOD_S = 0.1
JERK_STEP = 0.25  # j_max * T


def parameters(**changes: Any) -> ControllerParameters:
    data = load_json(V1_CLEAN, ControllerParameters).model_dump() | changes
    return ControllerParameters.model_validate(data)


def make(desired_speed_mps: float = 30.0, **changes: Any) -> AccAebController:
    controller = AccAebController()
    config = ControllerConfig(desired_speed_mps=desired_speed_mps, parameters=parameters(**changes))
    controller.reset(config, PERIOD_S)
    return controller


def observe(speed: float, gap: float | None = None, rel: float | None = None) -> VehicleObservation:
    return VehicleObservation(
        ego_speed_mps=speed,
        lead_detected=gap is not None,
        lead_distance_m=gap,
        lead_relative_speed_mps=rel,
    )


def state_of(controller: AccAebController) -> ControllerState:
    """Read the state through a call, so that type checkers do not narrow it between steps."""
    return controller.state


def command(controller: AccAebController, observation: VehicleObservation) -> float:
    return controller.act(observation).acceleration_mps2


def settle(controller: AccAebController, observation: VehicleObservation, steps: int = 60) -> float:
    """Repeat one observation until the jerk limit no longer constrains the command."""
    for _ in range(steps):
        result = command(controller, observation)
    return result


# --- configuration ------------------------------------------------------------------


def test_v1_clean_is_the_tuning_of_every_example_scenario() -> None:
    v1_clean = load_json(V1_CLEAN, ControllerParameters)
    assert v1_clean.name == "v1_clean"
    for name in SCENARIO_NAMES:
        assert load_scenario(SCENARIO_DIR / f"{name}.json").controller.parameters == v1_clean


@pytest.mark.parametrize(
    ("changes", "message"),
    [
        ({"aeb_deceleration_mps2": 3.0}, "aeb_deceleration_mps2 must be at least"),
        ({"standstill_hold_deceleration_mps2": 4.0}, "must not exceed max_deceleration"),
        ({"max_jerk_mps3": 0.0}, "greater than 0"),
        ({"aeb_ttc_threshold_s": math.nan}, "finite number"),
        ({"unknown_gain": 1.0}, "Extra inputs are not permitted"),
    ],
)
def test_inconsistent_parameters_are_rejected(changes: dict[str, Any], message: str) -> None:
    with pytest.raises(ValidationError, match=message):
        parameters(**changes)


def test_controller_satisfies_the_interface() -> None:
    assert isinstance(AccAebController(), DrivingController)


# --- free driving -------------------------------------------------------------------


def test_free_driving_tracks_the_set_speed() -> None:
    controller = make()
    assert command(controller, observe(28.0)) == pytest.approx(JERK_STEP)  # jerk-limited from 0
    assert settle(controller, observe(28.0)) == pytest.approx(0.8)  # 0.4 * (30 - 28)
    assert state_of(controller) is ControllerState.FREE_DRIVING


def test_free_driving_acceleration_is_capped() -> None:
    controller = make()
    assert settle(controller, observe(10.0)) == pytest.approx(2.0)  # 0.4 * 20 = 8, capped


def test_a_distant_lead_does_not_constrain() -> None:
    controller = make()
    settle(controller, observe(28.0, gap=150.0, rel=0.0))
    assert state_of(controller) is ControllerState.FREE_DRIVING


# --- following ----------------------------------------------------------------------


def test_following_uses_the_gap_law() -> None:
    controller = make()
    # d_desired = 4 + 1.8 * 20 = 40 m; 0.25 * (35 - 40) + 0.6 * (-1) = -1.85 m/s²
    assert settle(controller, observe(20.0, gap=35.0, rel=-1.0)) == pytest.approx(-1.85)
    assert state_of(controller) is ControllerState.FOLLOWING


def test_following_braking_is_capped_at_the_acc_limit() -> None:
    controller = make()
    # 0.25 * (30 - 40) + 0.6 * (-2) = -3.7, capped at -3.5; TTC 15 s, no AEB
    assert settle(controller, observe(20.0, gap=30.0, rel=-2.0)) == pytest.approx(-3.5)
    status = controller.status()
    assert status is not None
    assert status.acc_request_mps2 == pytest.approx(-3.5)
    assert not status.aeb_active


def test_zero_relative_speed_at_the_desired_gap_holds_speed() -> None:
    controller = make()
    gap = 4.0 + 1.8 * 30.0
    assert settle(controller, observe(30.0, gap=gap, rel=0.0)) == pytest.approx(0.0, abs=1e-12)
    status = controller.status()
    assert status is not None
    assert status.state is ControllerState.FOLLOWING  # the lead constrains as much as cruise
    assert status.perceived_ttc_s is None  # not closing
    assert not status.aeb_active


def test_zero_relative_speed_close_behind_never_triggers_aeb() -> None:
    controller = make()
    for _ in range(50):
        command(controller, observe(20.0, gap=0.5, rel=0.0))
        status = controller.status()
        assert status is not None
        assert not status.aeb_active


# --- lead vehicle deceleration ------------------------------------------------------


def test_lead_acceleration_is_estimated_from_consecutive_observations() -> None:
    estimator = LeadAccelerationEstimator(PERIOD_S)
    # ego at 30 m/s; lead slows from 30 to 29.2 m/s in 0.1 s: -8 m/s²
    assert estimator.update(lead_input(observe(30.0, 50.0, 0.0)), 30.0) == 0.0  # first sight
    gap = 50.0 + (0.0 - 0.8) / 2 * PERIOD_S
    assert estimator.update(lead_input(observe(30.0, gap, -0.8)), 30.0) == pytest.approx(-8.0)


def test_lead_switch_restarts_the_estimate() -> None:
    estimator = LeadAccelerationEstimator(PERIOD_S)
    estimator.update(lead_input(observe(25.0, 80.0, 0.0)), 25.0)
    # A slower vehicle cuts in 20 m ahead: the gap jumps by 60 m, not a deceleration.
    assert estimator.update(lead_input(observe(25.0, 20.0, -3.0)), 25.0) == 0.0
    assert estimator.update(None, 25.0) == 0.0


def test_a_braking_lead_raises_the_needed_deceleration() -> None:
    p = parameters()
    observation = observe(30.0, gap=40.0, rel=-4.0)
    constant = assess_collision_risk(observation, p, 0.0)
    braking = assess_collision_risk(observation, p, -8.0)
    assert constant is not None
    assert braking is not None
    assert constant.required_deceleration_mps2 == pytest.approx(16.0 / 76.0)  # 4² / (2 * 38)
    # lead at 26 m/s stops in 26² / 16 = 42.25 m; 30² / (2 * (38 + 42.25)) = 5.607 m/s²
    assert braking.required_deceleration_mps2 == pytest.approx(900.0 / 160.5)
    assert not aeb_triggers(constant, 30.0, p)
    assert aeb_triggers(braking, 30.0, p)


def test_gentle_lead_braking_is_left_to_the_acc() -> None:
    controller = make(desired_speed_mps=15.0)
    gap, lead_speed = 22.0, 10.0
    for _ in range(20):  # lead brakes at 2.5 m/s², ego holds 10 m/s
        lead_speed -= 0.25
        gap += (lead_speed + 0.125 - 10.0) * PERIOD_S
        command(controller, observe(10.0, gap, lead_speed - 10.0))
        assert state_of(controller) is ControllerState.FOLLOWING


# --- emergency braking --------------------------------------------------------------


def test_short_ttc_triggers_full_aeb_braking_without_jerk_limit() -> None:
    controller = make()
    assert command(controller, observe(30.0, gap=20.0, rel=-15.0)) == -8.0  # TTC 1.33 s
    status = controller.status()
    assert status is not None
    assert status.state is ControllerState.EMERGENCY_BRAKING
    assert status.aeb_active
    assert status.requested_acceleration_mps2 == -8.0
    assert status.perceived_ttc_s == pytest.approx(20.0 / 15.0)


def test_needed_deceleration_alone_triggers_aeb() -> None:
    controller = make()
    # TTC 24 / 15 = 1.6 s > 1.5 s, but a_need = 15² / (2 * 22) = 5.11 >= 5
    assert command(controller, observe(30.0, gap=24.0, rel=-15.0)) == -8.0


def test_aeb_holds_until_the_gap_stops_closing_then_releases_gradually() -> None:
    controller = make()
    command(controller, observe(30.0, gap=20.0, rel=-15.0))
    # Still closing slowly with a long TTC: no new trigger, but AEB holds (hysteresis).
    assert command(controller, observe(20.0, gap=18.0, rel=-1.0)) == -8.0
    assert state_of(controller) is ControllerState.EMERGENCY_BRAKING
    # Gap no longer closing: AEB releases; braking is reduced at the jerk limit.
    assert command(controller, observe(15.0, gap=18.0, rel=0.5)) == pytest.approx(-8.0 + JERK_STEP)
    assert state_of(controller) is ControllerState.FOLLOWING


def test_aeb_brakes_to_standstill_and_then_holds() -> None:
    controller = make()
    command(controller, observe(30.0, gap=20.0, rel=-15.0))
    assert command(controller, observe(0.05, gap=3.0, rel=-0.05)) == pytest.approx(-8.0 + 0.25)
    assert state_of(controller) is ControllerState.STOPPED
    assert settle(controller, observe(0.0, gap=3.0, rel=0.0)) == pytest.approx(-1.0)


def test_disabled_aeb_never_brakes_beyond_the_acc_limit() -> None:
    controller = make(aeb_enabled=False)
    assert settle(controller, observe(30.0, gap=1.0, rel=-30.0)) == -3.5
    assert state_of(controller) is ControllerState.FOLLOWING


# --- standstill and stationary vehicles ---------------------------------------------


def test_approaching_a_stationary_vehicle() -> None:
    controller = make()
    # Far away: follow 0.25 * (100 - 40) + 0.6 * (-20) = 3 is below cruise 0.4 * 10 = 4,
    # so the stationary lead already constrains; TTC 5 s and a_need 2.04 m/s²: no AEB.
    settle(controller, observe(20.0, gap=100.0, rel=-20.0))
    assert state_of(controller) is ControllerState.FOLLOWING
    # TTC 25 / 20 = 1.25 s: emergency braking
    assert command(controller, observe(20.0, gap=25.0, rel=-20.0)) == -8.0


def test_stopped_behind_a_stationary_lead_does_not_creep_forward() -> None:
    controller = make()
    command(controller, observe(0.0, gap=10.0, rel=0.0))  # ACC asks 0.25 * 6 = 1.5 > 0.3
    assert state_of(controller) is ControllerState.FOLLOWING  # not yet stopped: request > 0
    controller = make()
    command(controller, observe(0.0, gap=3.0, rel=0.0))  # request -0.25: stop
    assert state_of(controller) is ControllerState.STOPPED
    # The gap grows a little (sensor jitter); the ACC now asks 0.5 m/s², lead still stationary.
    command(controller, observe(0.0, gap=6.0, rel=0.0))
    assert state_of(controller) is ControllerState.STOPPED


def test_drive_off_when_the_lead_moves_away() -> None:
    controller = make()
    command(controller, observe(0.0, gap=3.0, rel=0.0))
    assert state_of(controller) is ControllerState.STOPPED
    command(controller, observe(0.0, gap=4.0, rel=1.0))  # 0.25 * 0 + 0.6 * 1 = 0.6 >= 0.3
    assert state_of(controller) is ControllerState.FOLLOWING


def test_drive_off_when_the_lead_leaves() -> None:
    controller = make()
    command(controller, observe(0.0, gap=3.0, rel=0.0))
    command(controller, observe(0.0))
    assert state_of(controller) is ControllerState.FREE_DRIVING


def test_a_stopped_ego_does_not_trigger_aeb() -> None:
    controller = make()
    command(controller, observe(0.1, gap=0.5, rel=-0.1))  # at the standstill speed, closing
    assert state_of(controller) is not ControllerState.EMERGENCY_BRAKING


# --- invalid observations -----------------------------------------------------------


@pytest.mark.parametrize(
    "fields",
    [
        {"ego_speed_mps": math.nan, "lead_detected": False},
        {"ego_speed_mps": -1.0, "lead_detected": False},
        {
            "ego_speed_mps": 10.0,
            "lead_detected": True,
            "lead_distance_m": math.inf,
            "lead_relative_speed_mps": 0.0,
        },
        {
            "ego_speed_mps": 10.0,
            "lead_detected": True,
            "lead_distance_m": -0.1,
            "lead_relative_speed_mps": 0.0,
        },
        {"ego_speed_mps": 10.0, "lead_detected": True, "lead_distance_m": 5.0},
        {
            "ego_speed_mps": 10.0,
            "lead_detected": False,
            "lead_distance_m": 5.0,
            "lead_relative_speed_mps": 0.0,
        },
    ],
)
def test_malformed_observations_are_rejected_before_the_controller(fields: dict[str, Any]) -> None:
    with pytest.raises(ValidationError):
        VehicleObservation(**fields)


def test_a_reversing_lead_is_treated_as_stationary() -> None:
    implausible, stationary = make(), make()
    assert command(implausible, observe(20.0, 50.0, -35.0)) == command(
        stationary, observe(20.0, 50.0, -20.0)
    )


def test_act_before_reset_is_an_error() -> None:
    with pytest.raises(RuntimeError, match="reset"):
        AccAebController().act(observe(10.0))


@pytest.mark.parametrize("period", [0.0, -0.1, math.nan, math.inf])
def test_invalid_control_period_is_rejected(period: float) -> None:
    config = ControllerConfig(desired_speed_mps=30.0, parameters=parameters())
    with pytest.raises(ValueError, match="control_period_s"):
        AccAebController().reset(config, period)


# --- numerical boundary conditions --------------------------------------------------


def test_zero_gap_while_closing_is_an_immediate_emergency() -> None:
    risk = assess_collision_risk(observe(10.0, gap=0.0, rel=-5.0), parameters())
    assert risk is not None
    assert risk.ttc_s == 0.0
    assert risk.required_deceleration_mps2 == math.inf
    assert command(make(), observe(10.0, gap=0.0, rel=-5.0)) == -8.0


def test_gap_equal_to_the_margin_needs_infinite_deceleration() -> None:
    risk = assess_collision_risk(observe(10.0, gap=2.0, rel=-1.0), parameters())
    assert risk is not None
    assert risk.required_deceleration_mps2 == math.inf


def test_closing_speed_at_the_minimum_is_ignored() -> None:
    p = parameters()
    at_minimum = assess_collision_risk(observe(10.0, gap=0.1, rel=-0.5), p)
    above = assess_collision_risk(observe(10.0, gap=0.1, rel=-0.5 - 1e-9), p)
    assert at_minimum is not None
    assert above is not None
    assert at_minimum.ttc_s is None
    assert not aeb_triggers(at_minimum, 10.0, p)
    assert above.ttc_s is not None
    assert aeb_triggers(above, 10.0, p)


def test_ttc_exactly_at_the_threshold_triggers() -> None:
    p = parameters()
    risk = assess_collision_risk(observe(20.0, gap=15.0, rel=-10.0), p)  # a_need 3.85 < 5
    assert risk is not None
    assert risk.ttc_s == 1.5
    assert aeb_triggers(risk, 20.0, p)


def test_jerk_limit_is_symmetric_and_exact() -> None:
    assert limit_jerk(5.0, 0.0, 2.5, 0.1) == pytest.approx(0.25)
    assert limit_jerk(-5.0, 0.0, 2.5, 0.1) == pytest.approx(-0.25)
    assert limit_jerk(0.1, 0.0, 2.5, 0.1) == 0.1


@pytest.mark.parametrize("speed", [0.0, 0.1, 5.0, 30.0, 70.0])
@pytest.mark.parametrize(
    ("gap", "rel"), [(None, None), (0.0, 0.0), (0.0, -70.0), (2.0, -0.5), (500.0, 100.0)]
)
def test_every_command_and_status_is_valid(
    speed: float, gap: float | None, rel: float | None
) -> None:
    controller = make(desired_speed_mps=70.0)
    previous = 0.0
    for _ in range(5):
        action = controller.act(observe(speed, gap, rel))
        ControllerAction.model_validate(action.model_dump())  # within the schema limits
        assert -8.0 <= action.acceleration_mps2 <= 2.0
        status = controller.status()
        assert status is not None
        if not status.aeb_active:
            assert abs(action.acceleration_mps2 - previous) <= JERK_STEP + 1e-12
        previous = action.acceleration_mps2


# --- reset and determinism ----------------------------------------------------------


def test_reset_clears_the_previous_run() -> None:
    controller = make()
    command(controller, observe(30.0, gap=20.0, rel=-15.0))
    assert state_of(controller) is ControllerState.EMERGENCY_BRAKING
    controller.reset(ControllerConfig(desired_speed_mps=30.0, parameters=parameters()), PERIOD_S)
    assert state_of(controller) is ControllerState.FREE_DRIVING
    assert controller.status() is None
    assert command(controller, observe(28.0)) == pytest.approx(JERK_STEP)  # from 0 again


def test_status_is_none_before_the_first_step() -> None:
    assert make().status() is None


def test_same_inputs_give_the_same_commands() -> None:
    sequence = [observe(30.0, 60.0 - 2.0 * k, -0.5 * k) for k in range(30)]
    first, second = make(), make()
    assert [first.act(o) for o in sequence] == [second.act(o) for o in sequence]
    assert first.status() == second.status()


def test_acc_request_is_independent_of_controller_state() -> None:
    request = acc_request(observe(20.0, gap=35.0, rel=-1.0), 30.0, parameters())
    assert request.acceleration_mps2 == pytest.approx(-1.85)
    assert request.lead_constrains
    assert request.desired_gap_m == pytest.approx(40.0)
