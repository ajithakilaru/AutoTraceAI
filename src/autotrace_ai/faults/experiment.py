"""Running experiments: a scenario with a hidden fault, alone or paired with a nominal run.

This module belongs to the simulation execution layer. It reads the hidden fault
configuration to set up the injector and returns, next to each run, the private label
:class:`~autotrace_ai.ground_truth.ExperimentGroundTruth`. Nothing here decides whether
a run failed: a fault being active and a safety requirement being violated are
different things, and requirements are judged by the safety oracle from true
kinematics alone. The comparison below only reports what was observed.
"""

from collections.abc import Callable
from dataclasses import dataclass

from autotrace_ai.control.controller import AccAebController
from autotrace_ai.faults.injector import SyntheticFaultInjector
from autotrace_ai.ground_truth.faults import (
    ExperimentGroundTruth,
    ExperimentSpec,
    FaultConfig,
    FaultType,
)
from autotrace_ai.ground_truth.reference import WorldState
from autotrace_ai.interfaces.blind import DrivingController
from autotrace_ai.interfaces.execution import ObservationProcessor, SimulationBackend
from autotrace_ai.scenarios.feasibility import require_feasible
from autotrace_ai.schemas.intervention import Intervention
from autotrace_ai.schemas.scenario import ScenarioConfig
from autotrace_ai.simulation.observation import IdealLeadObservationProcessor
from autotrace_ai.simulation.runner import RunOutcome, run_scenario


@dataclass(frozen=True)
class ExperimentRun:
    """One executed experiment.

    ``outcome.samples`` is public. ``outcome.trace``, ``outcome.signals`` and ``label``
    are ground truth and must not reach a blind component.
    """

    outcome: RunOutcome
    label: ExperimentGroundTruth


def run_experiment(
    spec: ExperimentSpec,
    backend: SimulationBackend,
    *,
    run_id: str,
    intervention: Intervention | None = None,
    controller: DrivingController | None = None,
    observation_processor: ObservationProcessor | None = None,
    on_state: Callable[[WorldState], None] | None = None,
) -> ExperimentRun:
    """Run the scenario of ``spec`` with its fault injected.

    Args:
        spec: Scenario and hidden fault.
        backend: Simulator adapter, owned and closed by the caller.
        run_id: Opaque identifier. It must not encode the fault or the pairing, so do
            not derive it from the experiment hash or name it after the fault.
        intervention: Components to keep nominal, for counterfactual runs.
        controller: Controller under test; a new ``AccAebController`` by default.
        observation_processor: Fault-free sensor; the ideal lead sensor by default.
        on_state: Called with every true state.

    Raises:
        ScenarioFeasibilityError: If the scenario is valid but not feasible.
        SimulationError: If the simulator fails.
    """
    require_feasible(spec.scenario)
    restored = intervention or Intervention()
    injector = SyntheticFaultInjector()
    injector.reset(spec.fault, spec.scenario, restored)
    outcome = run_scenario(
        spec.scenario,
        backend,
        controller or AccAebController(),
        observation_processor or IdealLeadObservationProcessor(),
        run_id=run_id,
        fault_injector=injector,
        on_state=on_state,
    )
    label = ExperimentGroundTruth(
        run_id=run_id,
        scenario_hash=spec.scenario.scenario_hash(),
        experiment_hash=spec.experiment_hash(),
        fault=spec.fault,
        intervention=restored,
    )
    return ExperimentRun(outcome=outcome, label=label)


@dataclass(frozen=True)
class PairedRuns:
    """A nominal and a faulty run of one unchanged scenario, with the same seed."""

    scenario: ScenarioConfig
    nominal: ExperimentRun
    faulty: ExperimentRun


def run_pair(
    scenario: ScenarioConfig,
    fault: FaultConfig,
    backend: SimulationBackend,
    *,
    nominal_run_id: str,
    fault_run_id: str,
    intervention: Intervention | None = None,
    controller_factory: Callable[[], DrivingController] = AccAebController,
) -> PairedRuns:
    """Run ``scenario`` once nominally and once with ``fault``.

    Both runs use the very same scenario object, so the base scenario, its hash and its
    seed are identical; only the hidden fault differs. Each run gets a fresh
    controller, a fresh sensor and a fresh injector.

    Args:
        scenario: Base scenario. It is not modified.
        fault: Fault of the second run.
        backend: Simulator adapter, reset for each run.
        nominal_run_id: Opaque identifier of the nominal run.
        fault_run_id: Opaque identifier of the faulty run.
        intervention: Components to keep nominal in the faulty run.
        controller_factory: Creates the controller under test for each run.

    Raises:
        ValueError: If the two run identifiers are equal.
        ScenarioFeasibilityError: If the scenario is valid but not feasible.
        SimulationError: If the simulator fails.
    """
    if nominal_run_id == fault_run_id:
        raise ValueError("the two runs of a pair need different run identifiers")
    nominal = run_experiment(
        ExperimentSpec(scenario=scenario, fault=FaultConfig(fault_type=FaultType.NOMINAL)),
        backend,
        run_id=nominal_run_id,
        controller=controller_factory(),
    )
    faulty = run_experiment(
        ExperimentSpec(scenario=scenario, fault=fault),
        backend,
        run_id=fault_run_id,
        intervention=intervention,
        controller=controller_factory(),
    )
    return PairedRuns(scenario=scenario, nominal=nominal, faulty=faulty)


@dataclass(frozen=True)
class ObservedBehaviour:
    """What one run did, read from its true trace, signals and public telemetry.

    These are observations for reporting, not safety verdicts.
    """

    termination: str
    collision_time_s: float | None
    min_true_gap_m: float | None
    """Smallest true gap to the lead in the ego lane, None if no lead was ever in range."""
    min_true_gap_time_s: float | None
    aeb_first_time_s: float | None
    """First step at which the controller reported AEB active; None if never."""
    final_ego_speed_mps: float
    max_distance_error_m: float
    """Largest |perceived - true| gap while a lead was detected."""
    max_relative_speed_error_mps: float
    """Largest |perceived - true| relative speed while a lead was detected."""
    max_actuation_error_mps2: float
    """Largest |applied - commanded| acceleration."""


def observe(run: ExperimentRun) -> ObservedBehaviour:
    """Summarise what ``run`` did."""
    outcome = run.outcome
    gaps = [
        (signal.time_s, signal.true_observation.lead_distance_m)
        for signal in outcome.signals.samples
        if signal.true_observation.lead_distance_m is not None
    ]
    min_time_s, min_gap_m = min(gaps, key=lambda item: item[1]) if gaps else (None, None)
    aeb_times = [
        sample.time_s
        for sample in outcome.samples
        if sample.controller_status is not None and sample.controller_status.aeb_active
    ]
    distance_errors = [0.0]
    speed_errors = [0.0]
    actuation_errors = [0.0]
    for signal in outcome.signals.samples:
        true, perceived = signal.true_observation, signal.perceived_observation
        if true.lead_distance_m is not None and perceived.lead_distance_m is not None:
            distance_errors.append(abs(perceived.lead_distance_m - true.lead_distance_m))
        if (
            true.lead_relative_speed_mps is not None
            and perceived.lead_relative_speed_mps is not None
        ):
            speed_errors.append(
                abs(perceived.lead_relative_speed_mps - true.lead_relative_speed_mps)
            )
        actuation_errors.append(
            abs(signal.applied_action.acceleration_mps2 - signal.commanded_action.acceleration_mps2)
        )
    return ObservedBehaviour(
        termination=outcome.termination_reason.value,
        collision_time_s=outcome.collision_time_s,
        min_true_gap_m=min_gap_m,
        min_true_gap_time_s=min_time_s,
        aeb_first_time_s=aeb_times[0] if aeb_times else None,
        final_ego_speed_mps=outcome.final_state.ego.speed_mps,
        max_distance_error_m=max(distance_errors),
        max_relative_speed_error_mps=max(speed_errors),
        max_actuation_error_mps2=max(actuation_errors),
    )


@dataclass(frozen=True)
class PairComparison:
    """How the faulty run of a pair differed from the nominal run."""

    nominal: ObservedBehaviour
    faulty: ObservedBehaviour
    first_signal_difference_time_s: float | None
    """First time the controller's perceived input or applied command differed; None
    if never. This is when the fault first had an effect, not its configured activation."""
    first_state_difference_time_s: float | None
    """First time the true vehicle states differed; None if the traces are identical."""
    identical: bool
    """Whether the true traces are bit-identical."""


def compare(pair: PairedRuns) -> PairComparison:
    """Compare the faulty run of ``pair`` with its nominal run."""
    nominal, faulty = pair.nominal.outcome, pair.faulty.outcome
    first_signal_s = None
    for a, b in zip(nominal.signals.samples, faulty.signals.samples, strict=False):
        if (a.perceived_observation, a.applied_action) != (
            b.perceived_observation,
            b.applied_action,
        ):
            first_signal_s = b.time_s
            break
    first_state_s = None
    nominal_digests, faulty_digests = nominal.step_digests(), faulty.step_digests()
    for index, (a_digest, b_digest) in enumerate(
        zip(nominal_digests, faulty_digests, strict=False)
    ):
        if a_digest != b_digest:
            first_state_s = faulty.trace.samples[index].time_s
            break
    if first_state_s is None and len(nominal_digests) != len(faulty_digests):
        shorter = min(len(nominal_digests), len(faulty_digests))
        first_state_s = nominal.trace.samples[min(shorter, len(nominal_digests) - 1)].time_s
    return PairComparison(
        nominal=observe(pair.nominal),
        faulty=observe(pair.faulty),
        first_signal_difference_time_s=first_signal_s,
        first_state_difference_time_s=first_state_s,
        identical=nominal.trace_digest == faulty.trace_digest,
    )
