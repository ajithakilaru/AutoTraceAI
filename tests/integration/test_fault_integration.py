"""Deterministic closed-loop tests of fault injection in HighwayEnv.

Each fault mechanism is run in paired experiments: the same scenario and seed, once
nominally and once with the fault. The tests check that the injection layer leaves a
nominal run bit-identical, that each mechanism changes the controller's signals exactly
as documented, that interventions restore nominal behaviour, that no fault information
reaches the public telemetry, and the observed outcome of every sample configuration.

Expected outcomes were measured with these exact configurations (seed 42) and are
deterministic. They are observations, not safety verdicts.
"""

import functools
import json
import math

import pytest

from autotrace_ai.faults.experiment import (
    PairedRuns,
    compare,
    run_experiment,
    run_pair,
)
from autotrace_ai.faults.injector import FAULT_COMPONENT
from autotrace_ai.ground_truth import ExperimentSpec, FaultConfig, FaultType
from autotrace_ai.scenarios import ScenarioFeasibilityError
from autotrace_ai.schemas import (
    Component,
    Intervention,
    ScenarioConfig,
    load_json,
    load_scenario,
)
from autotrace_ai.simulation.highway_env_backend import HighwayEnvBackend
from autotrace_ai.simulation.runner import RunOutcome
from tests.conftest import FAULT_DIR, SCENARIO_DIR, SCENARIO_NAMES, scenario_dict, set_path
from tests.golden_runs import load_golden

GOLDEN_DIGESTS = {run["case"]: run["trace_digest"] for run in load_golden()["runs"]}


def scenario(name: str) -> ScenarioConfig:
    return load_scenario(SCENARIO_DIR / f"{name}.json")


def fault(name: str) -> FaultConfig:
    return load_json(FAULT_DIR / f"{name}.json", FaultConfig)


@functools.cache
def pair(scenario_name: str, fault_name: str) -> PairedRuns:
    with HighwayEnvBackend() as backend:
        return run_pair(
            scenario(scenario_name),
            fault(fault_name),
            backend,
            nominal_run_id="run-a",
            fault_run_id="run-b",
        )


def run_with(
    scenario_name: str, fault_name: str, intervention: Intervention | None = None
) -> RunOutcome:
    spec = ExperimentSpec(scenario=scenario(scenario_name), fault=fault(fault_name))
    with HighwayEnvBackend() as backend:
        return run_experiment(spec, backend, run_id="run-c", intervention=intervention).outcome


FAULTS = [
    "braking_response_delay",
    "distance_observation_bias",
    "relative_velocity_observation_delay",
]


# --- nominal operation --------------------------------------------------------------


@pytest.mark.parametrize("name", SCENARIO_NAMES)
def test_nominal_run_through_the_injection_layer_matches_the_golden_run(name: str) -> None:
    nominal = pair(name, "nominal").nominal.outcome
    assert nominal.trace_digest == GOLDEN_DIGESTS[f"{name}/acc_aeb"]


@pytest.mark.parametrize("name", SCENARIO_NAMES)
def test_f00_signals_are_unchanged(name: str) -> None:
    for signal in pair(name, "nominal").faulty.outcome.signals.samples:
        assert signal.perceived_observation == signal.true_observation
        assert signal.applied_action == signal.commanded_action


@pytest.mark.parametrize("name", SCENARIO_NAMES)
def test_f00_pair_is_bit_identical(name: str) -> None:
    runs = pair(name, "nominal")
    assert compare(runs).identical
    assert runs.nominal.outcome.samples == runs.faulty.outcome.samples


# --- pairing ------------------------------------------------------------------------


@pytest.mark.parametrize("fault_name", FAULTS)
def test_pair_uses_one_unchanged_scenario_and_seed(fault_name: str) -> None:
    runs = pair("emergency_braking", fault_name)
    original = scenario("emergency_braking")
    assert runs.scenario == original
    assert runs.nominal.label.scenario_hash == runs.faulty.label.scenario_hash
    assert runs.nominal.label.scenario_hash == original.scenario_hash()
    assert runs.nominal.label.experiment_hash != runs.faulty.label.experiment_hash
    assert runs.nominal.label.fault.fault_type is FaultType.NOMINAL
    assert runs.faulty.label.fault == fault(fault_name)


def test_pair_needs_two_run_identifiers() -> None:
    with (
        HighwayEnvBackend() as backend,
        pytest.raises(ValueError, match="different run identifiers"),
    ):
        run_pair(
            scenario("stop_and_go"),
            fault("nominal"),
            backend,
            nominal_run_id="same",
            fault_run_id="same",
        )


@pytest.mark.parametrize("fault_name", FAULTS)
def test_fault_runs_are_reproducible(fault_name: str) -> None:
    again = run_with("emergency_braking", fault_name)
    assert again.trace_digest == pair("emergency_braking", fault_name).faulty.outcome.trace_digest


def test_infeasible_scenario_is_refused_before_simulation() -> None:
    data = set_path(scenario_dict("cut_in"), ("actors", 0, "vehicle", "initial_speed_mps"), 0.0)
    data = set_path(data, ("events", 1, "target_speed_mps"), 1.0)  # stopped while changing lane
    spec = ExperimentSpec(scenario=ScenarioConfig.model_validate(data), fault=fault("nominal"))
    with (
        HighwayEnvBackend() as backend,
        pytest.raises(ScenarioFeasibilityError, match="changes lane"),
    ):
        run_experiment(spec, backend, run_id="run-d")


# --- each mechanism changes the signals exactly as documented -----------------------


def test_f01_brake_reaches_the_vehicle_late_and_observations_are_untouched() -> None:
    config = fault("braking_response_delay")
    assert config.delay_s is not None
    outcome = pair("emergency_braking", "braking_response_delay").faulty.outcome
    signals = outcome.signals.samples
    steps = round(config.delay_s / 0.1)
    for index, signal in enumerate(signals):
        assert signal.perceived_observation == signal.true_observation
        commanded = signal.commanded_action.acceleration_mps2
        earlier = signals[max(0, index - steps)].commanded_action.acceleration_mps2
        expected = max(commanded, 0.0) + min(earlier, 0.0)
        assert signal.applied_action.acceleration_mps2 == pytest.approx(expected, abs=1e-12)
    assert any(s.applied_action != s.commanded_action for s in signals)


def test_f02_perceived_gap_is_the_true_gap_plus_the_bias() -> None:
    config = fault("distance_observation_bias")
    assert config.bias_m is not None
    outcome = pair("stop_and_go", "distance_observation_bias").faulty.outcome
    for signal in outcome.signals.samples:
        true, perceived = signal.true_observation, signal.perceived_observation
        assert perceived.lead_detected == true.lead_detected
        assert perceived.lead_relative_speed_mps == true.lead_relative_speed_mps
        assert signal.applied_action == signal.commanded_action
        if true.lead_distance_m is not None:
            expected = min(500.0, max(0.0, true.lead_distance_m + config.bias_m))
            assert perceived.lead_distance_m == pytest.approx(expected, abs=1e-12)


def test_f03_perceived_relative_speed_is_the_true_value_from_the_delay_ago() -> None:
    config = fault("relative_velocity_observation_delay")
    assert config.delay_s is not None
    outcome = pair("emergency_braking", "relative_velocity_observation_delay").faulty.outcome
    signals = outcome.signals.samples
    steps = round(config.delay_s / 0.1)
    for index, signal in enumerate(signals):
        true, perceived = signal.true_observation, signal.perceived_observation
        assert perceived.lead_distance_m == true.lead_distance_m
        assert signal.applied_action == signal.commanded_action
        if index >= steps and all(s.true_observation.lead_detected for s in signals[: index + 1]):
            delayed = signals[index - steps].true_observation.lead_relative_speed_mps
            assert perceived.lead_relative_speed_mps == delayed


def test_late_activation_leaves_the_run_unchanged_until_the_fault_acts() -> None:
    config = fault("braking_response_delay_late_onset")
    comparison = compare(pair("emergency_braking", "braking_response_delay_late_onset"))
    assert comparison.first_signal_difference_time_s is not None
    assert comparison.first_state_difference_time_s is not None
    assert comparison.first_signal_difference_time_s >= config.activation_time_s
    assert comparison.first_state_difference_time_s > comparison.first_signal_difference_time_s


# --- interventions ------------------------------------------------------------------


@pytest.mark.parametrize("fault_name", FAULTS)
def test_restoring_the_faulty_component_reproduces_the_nominal_run(fault_name: str) -> None:
    component = FAULT_COMPONENT[fault(fault_name).fault_type]
    assert component is not None
    restored = run_with("emergency_braking", fault_name, Intervention(restore_nominal=(component,)))
    assert (
        restored.trace_digest == pair("emergency_braking", fault_name).nominal.outcome.trace_digest
    )


@pytest.mark.parametrize("fault_name", FAULTS)
def test_restoring_unrelated_components_leaves_the_fault_run_unchanged(fault_name: str) -> None:
    component = FAULT_COMPONENT[fault(fault_name).fault_type]
    others = tuple(c for c in Component if c is not component)
    restored = run_with("emergency_braking", fault_name, Intervention(restore_nominal=others))
    assert (
        restored.trace_digest == pair("emergency_braking", fault_name).faulty.outcome.trace_digest
    )


def test_intervention_is_recorded_in_the_hidden_label() -> None:
    spec = ExperimentSpec(
        scenario=scenario("stop_and_go"), fault=fault("distance_observation_bias")
    )
    intervention = Intervention(restore_nominal=(Component.DISTANCE_SENSING,))
    with HighwayEnvBackend() as backend:
        run = run_experiment(spec, backend, run_id="run-e", intervention=intervention)
    assert run.label.intervention == intervention
    assert run.outcome.termination_reason.value == "completed"


# --- the public telemetry carries no fault information ------------------------------


@pytest.mark.parametrize("fault_name", FAULTS)
def test_public_telemetry_has_no_fault_fields(fault_name: str) -> None:
    samples = pair("stop_and_go", fault_name).faulty.outcome.samples
    text = json.dumps([sample.model_dump(mode="json") for sample in samples])
    for word in ("fault", "bias", "delay", "true_", "applied", "F01", "F02", "F03"):
        assert word not in text


def test_public_telemetry_records_the_perceived_values() -> None:
    outcome = pair("stop_and_go", "distance_observation_bias").faulty.outcome
    for sample, signal in zip(outcome.samples, outcome.signals.samples, strict=True):
        assert sample.observation == signal.perceived_observation
        assert sample.action == signal.commanded_action


# --- background traffic -------------------------------------------------------------


@pytest.mark.parametrize("name", ["emergency_braking_traffic", "cut_in_traffic"])
def test_background_traffic_in_other_lanes_does_not_change_the_ego(name: str) -> None:
    full = scenario(name)
    spec = ExperimentSpec(scenario=full.without_background(), fault=fault("nominal"))
    with HighwayEnvBackend() as backend:
        reduced = run_experiment(spec, backend, run_id="run-f").outcome
    with_traffic = pair(name, "nominal").nominal.outcome
    assert [s.ego for s in with_traffic.trace.samples] == [s.ego for s in reduced.trace.samples]
    assert len(with_traffic.final_state.actors) > len(reduced.final_state.actors)


# --- observed outcomes of the sample configurations ---------------------------------

# (scenario, fault, termination, collision time s, min true gap m, first AEB s)
DEMONSTRATIONS = [
    # Nominal runs of the example scenarios: all complete.
    ("emergency_braking", "nominal", "completed", None, 32.61, 6.0),
    ("cut_in", "nominal", "completed", None, 20.05, None),
    ("stop_and_go", "nominal", "completed", None, 4.96, None),
    ("emergency_braking_traffic", "nominal", "completed", None, 32.61, 6.0),
    ("cut_in_traffic", "nominal", "completed", None, 20.05, None),
    # A scenario that fails without any fault.
    ("cut_in_close", "nominal", "collision", 6.05, 0.1, 5.6),
    # Fault-related collisions.
    ("emergency_braking", "braking_response_delay_severe", "collision", 9.55, 0.0, 5.9),
    ("emergency_braking", "braking_response_delay_late_onset", "collision", 9.6, 0.0, 5.8),
    ("emergency_braking", "relative_velocity_observation_delay_severe", "collision", 9.4, 0.0, 8.5),
    (
        "emergency_braking_traffic",
        "relative_velocity_observation_delay_severe",
        "collision",
        9.4,
        0.0,
        8.5,
    ),
    ("stop_and_go", "distance_observation_bias", "collision", 8.55, 0.0, None),
    # Active faults without a collision.
    ("emergency_braking", "braking_response_delay", "completed", None, 19.08, 5.8),
    ("emergency_braking", "distance_observation_bias", "completed", None, 23.49, 6.2),
    ("emergency_braking", "relative_velocity_observation_delay", "completed", None, 21.55, 6.3),
    ("stop_and_go", "distance_observation_bias_mild", "completed", None, 0.96, None),
    ("stop_and_go", "relative_velocity_observation_delay", "completed", None, 4.31, None),
    ("cut_in", "braking_response_delay", "completed", None, 18.25, None),
    # Faults that do not reduce the minimum gap (documented in docs/faults.md).
    ("stop_and_go", "distance_observation_bias_conservative", "completed", None, 12.96, None),
    ("stop_and_go", "braking_response_delay", "completed", None, 5.44, None),
    ("cut_in", "relative_velocity_observation_delay", "completed", None, 20.05, None),
    ("cut_in", "distance_observation_bias", "completed", None, 20.05, None),
]


@pytest.mark.parametrize(
    ("scenario_name", "fault_name", "termination", "collision_s", "min_gap_m", "aeb_s"),
    DEMONSTRATIONS,
    ids=[f"{s}+{f}" for s, f, *_ in DEMONSTRATIONS],
)
def test_sample_configuration_outcome(
    scenario_name: str,
    fault_name: str,
    termination: str,
    collision_s: float | None,
    min_gap_m: float,
    aeb_s: float | None,
) -> None:
    observed = compare(pair(scenario_name, fault_name)).faulty
    assert observed.termination == termination
    if collision_s is None:
        assert observed.collision_time_s is None
    else:
        assert observed.collision_time_s == pytest.approx(collision_s, abs=1e-6)
    assert observed.min_true_gap_m == pytest.approx(min_gap_m, abs=0.005)
    if aeb_s is None:
        assert observed.aeb_first_time_s is None
    else:
        assert observed.aeb_first_time_s == pytest.approx(aeb_s, abs=1e-6)


def test_a_fault_is_not_a_failure_and_a_failure_is_not_a_fault() -> None:
    # Fault active, run completes with a larger gap than nominal.
    conservative = compare(pair("stop_and_go", "distance_observation_bias_conservative"))
    assert not conservative.identical
    assert conservative.faulty.collision_time_s is None
    assert conservative.faulty.min_true_gap_m is not None
    assert conservative.nominal.min_true_gap_m is not None
    assert conservative.faulty.min_true_gap_m > conservative.nominal.min_true_gap_m
    # No fault, and the run collides.
    close = pair("cut_in_close", "nominal")
    assert close.nominal.label.fault.fault_type is FaultType.NOMINAL
    assert close.nominal.outcome.collision_time_s is not None
    assert math.isclose(close.nominal.outcome.collision_time_s, 6.05, abs_tol=1e-6)
