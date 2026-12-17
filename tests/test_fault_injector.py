"""Unit tests of the synthetic fault mechanisms F00 to F03 and the injector."""

import pytest

from autotrace_ai.faults.injector import FAULT_COMPONENT, SyntheticFaultInjector
from autotrace_ai.faults.mechanisms import (
    BrakingResponseDelay,
    DistanceObservationBias,
    RelativeSpeedObservationDelay,
)
from autotrace_ai.ground_truth import FaultConfig, FaultType
from autotrace_ai.interfaces.execution import FaultInjector
from autotrace_ai.schemas import (
    Component,
    ControllerAction,
    Intervention,
    VehicleObservation,
    load_scenario,
)
from tests.conftest import SCENARIO_DIR

PERIOD_S = 0.1
SCENARIO = load_scenario(SCENARIO_DIR / "emergency_braking.json")


def lead(distance_m: float = 30.0, relative_mps: float = -2.0) -> VehicleObservation:
    return VehicleObservation(
        ego_speed_mps=20.0,
        lead_detected=True,
        lead_distance_m=distance_m,
        lead_relative_speed_mps=relative_mps,
    )


NO_LEAD = VehicleObservation(ego_speed_mps=20.0, lead_detected=False)


def command(acceleration_mps2: float) -> ControllerAction:
    return ControllerAction(acceleration_mps2=acceleration_mps2, steering_angle_rad=0.05)


def injector_for(
    fault: FaultConfig, intervention: Intervention | None = None
) -> SyntheticFaultInjector:
    injector = SyntheticFaultInjector()
    injector.reset(fault, SCENARIO, intervention)
    return injector


F01 = FaultConfig(fault_type=FaultType.BRAKING_RESPONSE_DELAY, delay_s=0.3)
F02 = FaultConfig(fault_type=FaultType.DISTANCE_OBSERVATION_BIAS, bias_m=5.0)
F03 = FaultConfig(fault_type=FaultType.RELATIVE_VELOCITY_OBSERVATION_DELAY, delay_s=0.3)
F00 = FaultConfig(fault_type=FaultType.NOMINAL)


# --- identity -----------------------------------------------------------------------


def test_fault_codes_are_f00_to_f03() -> None:
    assert [fault_type.code for fault_type in FaultType] == ["F00", "F01", "F02", "F03"]


def test_injector_implements_the_interface() -> None:
    assert isinstance(SyntheticFaultInjector(), FaultInjector)


def test_every_fault_type_has_a_component_mapping() -> None:
    assert set(FAULT_COMPONENT) == set(FaultType)
    assert FAULT_COMPONENT[FaultType.NOMINAL] is None
    mapped = [c for c in FAULT_COMPONENT.values() if c is not None]
    assert sorted(mapped) == sorted(Component)  # one mechanism per component


def test_nominal_injector_passes_everything_through_unchanged() -> None:
    injector = injector_for(F00)
    assert injector.active_component is None
    for step in range(30):
        time_s = step * PERIOD_S
        observation = lead(30.0 - step, -2.0 + step * 0.1)
        action = command(-3.0 if step % 2 else 1.0)
        assert injector.apply_to_observation(observation, time_s) is observation
        assert injector.apply_to_action(action, time_s) is action


def test_injector_must_be_reset_before_use() -> None:
    injector = SyntheticFaultInjector()
    with pytest.raises(RuntimeError, match="reset"):
        injector.apply_to_observation(lead(), 0.0)
    with pytest.raises(RuntimeError, match="reset"):
        injector.apply_to_action(command(0.0), 0.0)


# --- F01 braking response delay -----------------------------------------------------


def test_f01_delays_the_brake_part_and_passes_the_drive_part() -> None:
    mechanism = BrakingResponseDelay(delay_s=0.3, activation_time_s=0.0)
    commands = [1.0, 1.0, -4.0, -4.0, -4.0, -4.0, -4.0, 0.5, 0.5, 0.5, 0.5]
    applied = [
        mechanism.apply(command(a), step * PERIOD_S).acceleration_mps2
        for step, a in enumerate(commands)
    ]
    assert applied == pytest.approx(
        [
            1.0,  # drive passes at once
            1.0,
            0.0,  # braking requested: throttle released, brake not yet there (coasting)
            0.0,
            0.0,
            -4.0,  # brake arrives 0.3 s after it was commanded at 0.2 s
            -4.0,
            0.5 - 4.0,  # released brake still acts while the throttle returns at once
            0.5 - 4.0,
            0.5 - 4.0,
            0.5,
        ]
    )


def test_f01_leaves_steering_unchanged() -> None:
    mechanism = BrakingResponseDelay(delay_s=0.3, activation_time_s=0.0)
    for step in range(5):
        assert mechanism.apply(command(-2.0), step * PERIOD_S).steering_angle_rad == 0.05


def test_f01_passes_commands_before_activation() -> None:
    mechanism = BrakingResponseDelay(delay_s=0.5, activation_time_s=1.0)
    for step in range(10):  # 0.0 to 0.9 s
        assert mechanism.apply(command(-3.0), step * PERIOD_S).acceleration_mps2 == -3.0


def test_f01_at_activation_holds_the_last_brake_until_the_delayed_one_arrives() -> None:
    mechanism = BrakingResponseDelay(delay_s=0.3, activation_time_s=1.0)
    applied = [
        mechanism.apply(command(-1.0 - 0.5 * step), step * PERIOD_S).acceleration_mps2
        for step in range(14)
    ]
    assert applied[9] == -5.5  # last command before activation, applied at once
    assert applied[10:13] == pytest.approx([-5.5, -5.5, -5.5])  # held
    assert applied[13] == pytest.approx(-6.0)  # commanded at 1.0 s, arrives at 1.3 s


def test_f01_applied_command_stays_in_the_schema_range() -> None:
    mechanism = BrakingResponseDelay(delay_s=0.2, activation_time_s=0.0)
    for step, a in enumerate([-12.0, -12.0, 6.0, 6.0, 6.0]):
        applied = mechanism.apply(command(a), step * PERIOD_S).acceleration_mps2
        assert -12.0 <= applied <= 6.0


# --- F02 distance observation bias --------------------------------------------------


def test_f02_adds_the_bias_to_the_distance_only() -> None:
    mechanism = DistanceObservationBias(bias_m=5.0, activation_time_s=0.0)
    biased = mechanism.apply(lead(30.0, -2.0), 0.0)
    assert biased.lead_distance_m == 35.0
    assert biased.lead_relative_speed_mps == -2.0
    assert biased.ego_speed_mps == 20.0


@pytest.mark.parametrize(
    ("distance_m", "bias_m", "expected_m"),
    [(3.0, -5.0, 0.0), (0.0, -1.0, 0.0), (498.0, 5.0, 500.0), (0.0, 2.0, 2.0)],
)
def test_f02_result_is_clipped_to_the_observation_range(
    distance_m: float, bias_m: float, expected_m: float
) -> None:
    mechanism = DistanceObservationBias(bias_m=bias_m, activation_time_s=0.0)
    assert mechanism.apply(lead(distance_m), 0.0).lead_distance_m == expected_m


def test_f02_neither_creates_nor_hides_a_lead() -> None:
    mechanism = DistanceObservationBias(bias_m=-50.0, activation_time_s=0.0)
    assert mechanism.apply(NO_LEAD, 0.0) is NO_LEAD
    assert mechanism.apply(lead(10.0), 0.1).lead_detected


def test_f02_is_inactive_before_its_activation_time() -> None:
    mechanism = DistanceObservationBias(bias_m=5.0, activation_time_s=2.0)
    assert mechanism.apply(lead(30.0), 1.9).lead_distance_m == 30.0
    # 20 x 0.1 s accumulates rounding error; activation still counts at 2.0 s.
    almost_two_s = sum([0.1] * 20)
    assert mechanism.apply(lead(30.0), almost_two_s).lead_distance_m == 35.0


@pytest.mark.parametrize("bias_m", [0.0, float("nan")])
def test_f02_rejects_a_zero_or_invalid_bias(bias_m: float) -> None:
    with pytest.raises(ValueError, match="bias_m"):
        DistanceObservationBias(bias_m=bias_m, activation_time_s=0.0)


# --- F03 relative velocity observation delay ----------------------------------------


def test_f03_delays_the_relative_speed_only() -> None:
    mechanism = RelativeSpeedObservationDelay(delay_s=0.3, activation_time_s=0.0)
    seen = [mechanism.apply(lead(50.0 - step, -float(step)), step * PERIOD_S) for step in range(8)]
    assert [o.lead_relative_speed_mps for o in seen] == [0.0, 0.0, 0.0, 0.0, -1.0, -2.0, -3.0, -4.0]
    assert [o.lead_distance_m for o in seen] == [50.0 - step for step in range(8)]  # current


def test_f03_starts_a_new_track_after_the_lead_is_lost() -> None:
    mechanism = RelativeSpeedObservationDelay(delay_s=0.3, activation_time_s=0.0)
    for step in range(5):
        mechanism.apply(lead(relative_mps=-5.0), step * PERIOD_S)
    assert mechanism.apply(NO_LEAD, 0.5) is NO_LEAD
    # Reacquired: the first measurement of the new track is delivered and held.
    seen = [
        mechanism.apply(
            lead(relative_mps=1.0 + step), (6 + step) * PERIOD_S
        ).lead_relative_speed_mps
        for step in range(5)
    ]
    assert seen == [1.0, 1.0, 1.0, 1.0, 2.0]


def test_f03_continues_the_track_when_the_lead_changes_without_loss() -> None:
    mechanism = RelativeSpeedObservationDelay(delay_s=0.2, activation_time_s=0.0)
    seen = [
        mechanism.apply(
            lead(40.0 if step < 3 else 12.0, -1.0 if step < 3 else -6.0), step * PERIOD_S
        ).lead_relative_speed_mps
        for step in range(6)
    ]
    assert seen == [-1.0, -1.0, -1.0, -1.0, -1.0, -6.0]  # old lead's value for 0.2 s


def test_f03_passes_through_before_activation() -> None:
    mechanism = RelativeSpeedObservationDelay(delay_s=0.5, activation_time_s=1.0)
    for step in range(10):
        relative_mps = -float(step)
        observation = lead(relative_mps=relative_mps)
        assert mechanism.apply(observation, step * PERIOD_S) is observation


# --- interventions ------------------------------------------------------------------


@pytest.mark.parametrize(
    ("fault", "component"),
    [
        (F01, Component.BRAKE_ACTUATION),
        (F02, Component.DISTANCE_SENSING),
        (F03, Component.RELATIVE_SPEED_SENSING),
    ],
)
def test_restoring_the_faulty_component_disables_the_mechanism(
    fault: FaultConfig, component: Component
) -> None:
    assert injector_for(fault).active_component is component
    restored = injector_for(fault, Intervention(restore_nominal=(component,)))
    assert restored.active_component is None
    for step in range(20):
        observation, action = lead(30.0 - step, -float(step)), command(-3.0 * (step % 2))
        assert restored.apply_to_observation(observation, step * PERIOD_S) is observation
        assert restored.apply_to_action(action, step * PERIOD_S) is action


@pytest.mark.parametrize("fault", [F01, F02, F03])
def test_restoring_other_components_changes_nothing(fault: FaultConfig) -> None:
    component = FAULT_COMPONENT[fault.fault_type]
    others = tuple(c for c in Component if c is not component)
    plain = injector_for(fault)
    restored = injector_for(fault, Intervention(restore_nominal=others))
    assert restored.active_component is component
    for step in range(20):
        time_s = step * PERIOD_S
        observation, action = lead(30.0 - step, -float(step)), command(-3.0 * (step % 2))
        assert restored.apply_to_observation(observation, time_s) == plain.apply_to_observation(
            observation, time_s
        )
        assert restored.apply_to_action(action, time_s) == plain.apply_to_action(action, time_s)


def test_intervention_is_sorted_and_rejects_duplicates() -> None:
    intervention = Intervention(
        restore_nominal=(Component.RELATIVE_SPEED_SENSING, Component.BRAKE_ACTUATION)
    )
    assert intervention.restore_nominal == (
        Component.BRAKE_ACTUATION,
        Component.RELATIVE_SPEED_SENSING,
    )
    with pytest.raises(ValueError, match="at most once"):
        Intervention(restore_nominal=(Component.DISTANCE_SENSING, Component.DISTANCE_SENSING))


# --- reset --------------------------------------------------------------------------


@pytest.mark.parametrize("fault", [F01, F03])
def test_reset_clears_the_delay_buffers(fault: FaultConfig) -> None:
    def run(injector: SyntheticFaultInjector) -> list[tuple[VehicleObservation, ControllerAction]]:
        return [
            (
                injector.apply_to_observation(lead(relative_mps=-float(step)), step * PERIOD_S),
                injector.apply_to_action(command(-0.5 * step), step * PERIOD_S),
            )
            for step in range(15)
        ]

    injector = injector_for(fault)
    first = run(injector)
    injector.reset(fault, SCENARIO)
    assert run(injector) == first  # same inputs after reset, same outputs


def test_reset_with_another_fault_replaces_the_mechanism() -> None:
    injector = injector_for(F01)
    injector.reset(F02, SCENARIO)
    assert injector.active_component is Component.DISTANCE_SENSING
    assert injector.apply_to_action(command(-5.0), 0.0).acceleration_mps2 == -5.0
