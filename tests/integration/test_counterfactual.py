"""Counterfactual investigations: findings, isolation, blindness, budget and evidence.

Tests named ``real`` run HighwayEnv through the hidden-run simulator. The others use a
scripted simulator that hands out edited copies of real runs, to reach situations that the
simulator does not produce on demand.
"""

import functools
import hashlib
import json
import runpy
import shutil
from collections.abc import Callable, Mapping
from dataclasses import dataclass, field, replace
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import pytest
from pydantic import ValidationError

from autotrace_ai import cli
from autotrace_ai.counterfactual.engine import (
    InterventionIsolationError,
    InvestigationOutcome,
    NotAFailureError,
    investigate,
    summarise,
    telemetry_digest,
)
from autotrace_ai.counterfactual.environment import changed_scenario
from autotrace_ai.counterfactual.hypotheses import generate_hypotheses
from autotrace_ai.counterfactual.report import render_report
from autotrace_ai.faults.composite import CompositeFaultInjector
from autotrace_ai.faults.counterfactual import (
    HiddenRunSimulator,
    load_investigation,
    observe_original,
    run_investigation,
    save_investigation,
    stored_run,
)
from autotrace_ai.faults.experiment import run_experiment
from autotrace_ai.faults.injector import FAULT_COMPONENT
from autotrace_ai.ground_truth import ExperimentSpec, FaultConfig, FaultType
from autotrace_ai.ground_truth.investigation import HiddenSetup, InvestigationGroundTruth
from autotrace_ai.interfaces.blind import CounterfactualSimulator
from autotrace_ai.schemas import (
    Component,
    Conclusion,
    EnvironmentChange,
    EnvironmentChangeKind,
    EvidenceEffect,
    ExperimentPurpose,
    FailureMode,
    FindingStatus,
    Hypothesis,
    HypothesisKind,
    Intervention,
    InvestigationConfig,
    InvestigationResult,
    InvestigationStrategy,
    InvestigationTermination,
    ObservedRun,
    RunSummary,
    ScenarioConfig,
    Verdict,
    load_scenario,
)
from autotrace_ai.schemas.investigation import effect_of
from autotrace_ai.simulation.highway_env_backend import HighwayEnvBackend
from autotrace_ai.storage.public import PublicStore
from tests.conftest import FAULT_DIR, REPO_ROOT, SCENARIO_DIR

CREATED = datetime(2026, 1, 1, tzinfo=UTC)
SAMPLE = REPO_ROOT / "datasets" / "sample"

SUPPORTED = FindingStatus.SUPPORTED_CONTRIBUTING_FACTOR
NOT_SUPPORTED = FindingStatus.NOT_SUPPORTED
INCONCLUSIVE = FindingStatus.INCONCLUSIVE

BRAKE, DISTANCE, SPEED = (
    Component.BRAKE_ACTUATION,
    Component.DISTANCE_SENSING,
    Component.RELATIVE_SPEED_SENSING,
)
NOMINAL = FaultConfig(fault_type=FaultType.NOMINAL)
BIAS = FaultConfig(fault_type=FaultType.DISTANCE_OBSERVATION_BIAS, bias_m=8.0)
GAP = EnvironmentChange(kind=EnvironmentChangeKind.LARGER_INITIAL_GAP, gap_increase_m=20.0)


def brake(delay_s: float, start_s: float = 0.0) -> FaultConfig:
    return FaultConfig(
        fault_type=FaultType.BRAKING_RESPONSE_DELAY, delay_s=delay_s, activation_time_s=start_s
    )


def speed(delay_s: float) -> FaultConfig:
    return FaultConfig(fault_type=FaultType.RELATIVE_VELOCITY_OBSERVATION_DELAY, delay_s=delay_s)


SINGLE_FAULTS = [
    ("emergency_braking", brake(1.5)),
    ("stop_and_go", BIAS),
    ("emergency_braking", speed(2.0)),
]


def scenario(name: str) -> ScenarioConfig:
    return load_scenario(SCENARIO_DIR / f"{name}.json")


Investigated = tuple[InvestigationOutcome, ObservedRun, InvestigationGroundTruth]


def real(name: str, *faults: FaultConfig, **settings: Any) -> Investigated:
    with HighwayEnvBackend() as backend:
        return run_investigation(
            HiddenSetup(scenario=scenario(name), faults=faults),
            backend,
            InvestigationConfig(**settings),
            created_at_utc=CREATED,
        )


cached_real = functools.cache(real)


def statuses(result: InvestigationResult) -> dict[tuple[Component, ...], FindingStatus]:
    found: dict[tuple[Component, ...], FindingStatus] = {}
    for hypothesis, finding in zip(result.hypotheses, result.findings, strict=True):
        found[hypothesis.components] = finding.status
    return found


# Findings on real failures.


@pytest.mark.parametrize(("name", "fault"), SINGLE_FAULTS)
def test_real_single_fault_supports_its_component_only(name: str, fault: FaultConfig) -> None:
    result = cached_real(name, fault)[0].result
    injected = FAULT_COMPONENT[fault.fault_type]
    assert injected is not None
    assert result.reproduced
    assert result.conclusion is Conclusion.ONE_SUPPORTED_FACTOR
    expected: dict[tuple[Component, ...], FindingStatus] = {(): NOT_SUPPORTED}
    for component in Component:
        expected[(component,)] = SUPPORTED if component is injected else NOT_SUPPORTED
    assert statuses(result) == expected
    # The telemetry rules point at the right component first.
    assert result.hypotheses[0].components == (injected,)


def test_real_failure_without_a_fault_is_put_down_to_the_scenario() -> None:
    result = cached_real("cut_in_close", NOMINAL, test_pairs=True)[0].result
    assert result.conclusion is Conclusion.SCENARIO_DIFFICULTY
    assert {s for c, s in statuses(result).items() if c} == {NOT_SUPPORTED}
    assert all(h.kind is not HypothesisKind.COMPONENT_PAIR for h in result.hypotheses)


def test_real_fault_in_a_failure_that_happens_anyway_is_not_supported() -> None:
    result = real("cut_in_close", brake(1.5))[0].result
    effects = {e.hypothesis_id: e.effect for e in result.evidence}
    brake_id = next(h.hypothesis_id for h in result.hypotheses if h.components == (BRAKE,))
    assert effects[brake_id] is EvidenceEffect.FAILURE_REMAINS
    assert statuses(result)[(BRAKE,)] is NOT_SUPPORTED
    assert result.conclusion is Conclusion.SCENARIO_DIFFICULTY


def test_real_two_faults_of_which_each_repair_suffices_are_both_reported() -> None:
    result = real("emergency_braking", brake(0.8), speed(1.0))[0].result
    assert result.conclusion is Conclusion.MULTIPLE_SUPPORTED_FACTORS
    assert statuses(result)[(BRAKE,)] is SUPPORTED
    assert statuses(result)[(SPEED,)] is SUPPORTED
    assert any("may interact" in note for note in result.ambiguities)


def test_real_joint_faults_need_a_paired_repair() -> None:
    faults = (brake(1.5), speed(2.0))
    alone = real("emergency_braking", *faults)[0].result
    assert alone.conclusion is Conclusion.INCONCLUSIVE
    assert any("Pairs were not tested" in note for note in alone.ambiguities)

    paired = real("emergency_braking", *faults, test_pairs=True)[0].result
    assert paired.conclusion is Conclusion.JOINT_FACTORS
    found = statuses(paired)
    assert found[(BRAKE, SPEED)] is SUPPORTED
    # Each acted, so neither may be ruled out by its single repair.
    assert found[(BRAKE,)] is INCONCLUSIVE
    assert found[(SPEED,)] is INCONCLUSIVE
    assert found[(DISTANCE,)] is NOT_SUPPORTED


# Isolation and reproducibility.


def test_real_repairs_keep_the_scenario_seed_and_initial_state() -> None:
    outcome, original, _ = cached_real("emergency_braking", brake(1.5))
    assert original.result is not None
    first = original.result.samples[0].ego
    for run_id, run in outcome.runs.items():
        assert run.result is not None
        assert outcome.scenarios[run_id] == scenario("emergency_braking")
        assert run.result.metadata.scenario_hash == original.result.metadata.scenario_hash
        assert run.result.metadata.seed == original.result.metadata.seed
        assert run.result.samples[0].ego == first


def test_real_repair_equals_a_nominal_run_and_leaves_traffic_policy_alone() -> None:
    chosen = scenario("emergency_braking")
    repair = Intervention(restore_nominal=(BRAKE,))
    with HighwayEnvBackend() as backend:

        def trace(fault: FaultConfig, intervention: Intervention | None = None) -> Any:
            spec = ExperimentSpec(scenario=chosen, fault=fault)
            run = run_experiment(spec, backend, run_id="t", intervention=intervention)
            return run.outcome.trace

        original, repaired, nominal = (
            trace(brake(1.5)),
            trace(brake(1.5), repair),
            trace(NOMINAL),
        )
    assert repaired == nominal
    shared = list(zip(original.samples, repaired.samples, strict=False))[:-1]
    # Up to the collision the scripted actors do the same in both runs, while the ego's
    # closed loop is computed anew instead of being replayed.
    assert all(a.actors == b.actors for a, b in shared)
    assert any(a.ego != b.ego for a, b in shared)


@pytest.mark.parametrize("strategy", InvestigationStrategy)
def test_real_investigations_are_reproducible(strategy: InvestigationStrategy) -> None:
    results = [real("stop_and_go", BIAS, strategy=strategy, strategy_seed=3)[0] for _ in range(2)]
    assert results[0].result == results[1].result
    digests = [
        {k: telemetry_digest(r.result) for k, r in o.runs.items() if r.result} for o in results
    ]
    assert digests[0] == digests[1]


def test_composite_injector_equals_the_single_one() -> None:
    chosen = scenario("stop_and_go")
    with HighwayEnvBackend() as backend:
        spec = ExperimentSpec(scenario=chosen, fault=BIAS)
        single = run_experiment(spec, backend, run_id="r").outcome
        setup = HiddenSetup(scenario=chosen, faults=(BIAS,))
        composite, _ = observe_original(setup, backend, run_id="r")
    assert composite.result is not None
    assert composite.result.samples == single.samples
    with pytest.raises(ValueError, match="at most once"):
        CompositeFaultInjector((BIAS,)).reset(BIAS, chosen)
    with pytest.raises(RuntimeError, match="reset"):
        CompositeFaultInjector().apply_to_action(single.samples[0].action, 0.0)


# Blindness.

HIDDEN_WORDS = ("fault", "bias", '"delay_s"', "true_", "experiment_hash", "injected")


def test_real_public_record_contains_nothing_hidden() -> None:
    outcome, _, hidden = cached_real("stop_and_go", BIAS)
    for text in (outcome.result.model_dump_json(), render_report(outcome.result)):
        assert not [word for word in HIDDEN_WORDS if word in text.lower()]
    assert "distance_observation_bias" in hidden.model_dump_json()


def test_real_result_depends_on_public_behaviour_only() -> None:
    # A fault that would start after the collision changes the setup, not the behaviour.
    without = cached_real("cut_in_close", NOMINAL)[0].result
    dormant = real("cut_in_close", brake(1.5, start_s=8.0))[0].result
    assert dormant == without


def test_the_report_never_states_a_claim_without_its_status() -> None:
    result = cached_real("stop_and_go", BIAS)[0].result
    lines = render_report(result).splitlines()
    label = {SUPPORTED: "SUPPORTED", NOT_SUPPORTED: "NOT_SUPPORTED"}
    for hypothesis, finding in zip(result.hypotheses, result.findings, strict=True):
        assert " may " in hypothesis.statement
        stated = [line for line in lines if hypothesis.statement in line]
        assert len(stated) == 1
        assert f"| {label[finding.status]} |" in stated[0]


def test_simulator_answers_with_public_data_only() -> None:
    with HighwayEnvBackend() as backend:
        simulator = HiddenRunSimulator(
            HiddenSetup(scenario=scenario("stop_and_go"), faults=(BIAS,)), backend
        )
        assert isinstance(simulator, CounterfactualSimulator)
        run = simulator.run(scenario("stop_and_go"), Intervention(), run_id="x")
    assert type(run) is ObservedRun
    assert not [w for w in HIDDEN_WORDS if w in run.model_dump_json().lower()]


# A scripted simulator.


@dataclass
class ScriptedSimulator:
    """Answers requests with prepared runs and records them.

    ``answers`` maps the restored components, or ``None`` for a changed scenario, to
    ``original``, ``passing``, ``invalid`` or a run. Everything else repeats the original.
    """

    base: ScenarioConfig
    original: ObservedRun
    passing: ObservedRun
    answers: Mapping[tuple[Component, ...] | None, str | ObservedRun] = field(default_factory=dict)
    seed_shift: int = 0
    requests: list[tuple[str, tuple[Component, ...]]] = field(default_factory=list)

    def run(
        self, scenario: ScenarioConfig, intervention: Intervention, *, run_id: str
    ) -> ObservedRun:
        same = scenario == self.base
        self.requests.append((scenario.scenario_hash(), intervention.restore_nominal))
        answer = self.answers.get(intervention.restore_nominal if same else None, "original")
        if answer == "invalid":
            return ObservedRun(result=None, verdict=Verdict.INVALID, error="simulation failed")
        run = {"original": self.original, "passing": self.passing}.get(str(answer))
        run = answer if isinstance(answer, ObservedRun) else run
        assert run is not None
        assert run.result is not None
        metadata = run.result.metadata.model_copy(
            update={
                "run_id": run_id,
                "scenario_hash": scenario.scenario_hash(),
                "seed": run.result.metadata.seed + self.seed_shift,
            }
        )
        return run.model_copy(
            update={"result": run.result.model_copy(update={"metadata": metadata})}
        )


@pytest.fixture
def scripted() -> ScriptedSimulator:
    outcome, original, _ = cached_real("stop_and_go", BIAS)
    passing = next(r for r in outcome.runs.values() if r.verdict is Verdict.PASS)
    return ScriptedSimulator(scenario("stop_and_go"), original, passing)


def ask(simulator: ScriptedSimulator, **settings: Any) -> InvestigationResult:
    return investigate(
        simulator.base,
        simulator.original,
        simulator,
        InvestigationConfig(**settings),
        created_at_utc=CREATED,
    ).result


# Budget, duplicates and termination.


@pytest.mark.parametrize("strategy", InvestigationStrategy)
@pytest.mark.parametrize("budget", range(1, 13))
def test_the_budget_is_never_exceeded(
    scripted: ScriptedSimulator, budget: int, strategy: InvestigationStrategy
) -> None:
    scripted.answers = {tuple(Component): "passing"}
    result = ask(
        scripted,
        max_simulations=budget,
        strategy=strategy,
        test_pairs=True,
        environment_changes=(GAP,),
    )
    needed = 1 + 3 + 1 + 3 + 1  # reproduction, singles, all nominal, pairs, environment
    assert result.simulations_used == len(scripted.requests) == min(budget, needed)
    exhausted = result.termination is InvestigationTermination.BUDGET_EXHAUSTED
    assert exhausted == (budget < needed)
    for finding in result.findings:
        if not finding.tested:
            assert finding.status is INCONCLUSIVE
            assert any(finding.hypothesis_id in note for note in result.ambiguities)


def test_no_request_is_simulated_twice(scripted: ScriptedSimulator) -> None:
    # In an emergency-braking scenario both factors end at the 4 m/s² floor.
    base = scenario("emergency_braking")
    original = cached_real("emergency_braking", brake(1.5))[1]
    simulator = replace(scripted, base=base, original=original, requests=[])
    changes = tuple(
        EnvironmentChange(kind=EnvironmentChangeKind.GENTLER_BRAKING, braking_scale=scale)
        for scale in (0.3, 0.2)
    )
    result = ask(simulator, environment_changes=changes, test_pairs=True, max_simulations=20)
    assert len(set(simulator.requests)) == len(simulator.requests) == result.simulations_used
    reused = [e for e in result.experiments if e.reused_run]
    assert len(reused) == 1
    assert len(result.lineage) == result.simulations_used
    with pytest.raises(ValidationError, match="distinct"):
        InvestigationConfig(environment_changes=(GAP, GAP))


def test_it_can_stop_at_the_first_support(scripted: ScriptedSimulator) -> None:
    scripted.answers = {(DISTANCE,): "passing"}
    result = ask(scripted, stop_at_first_support=True)
    assert result.termination is InvestigationTermination.SUPPORT_FOUND
    assert result.simulations_used == 2
    assert [f.tested for f in result.findings].count(False) == 3


def test_it_stops_after_too_many_unusable_runs(scripted: ScriptedSimulator) -> None:
    scripted.answers = {(c,): "invalid" for c in Component}
    result = ask(scripted, max_unusable_runs=2)
    assert result.termination is InvestigationTermination.TOO_MANY_UNUSABLE_RUNS
    assert result.simulations_used == 3
    assert {f.status for f in result.findings} == {INCONCLUSIVE}
    assert result.conclusion is Conclusion.INCONCLUSIVE


@pytest.mark.parametrize("again", ["passing", "invalid"])
def test_nothing_is_tested_unless_the_failure_repeats(
    scripted: ScriptedSimulator, again: str
) -> None:
    scripted.answers = {(): again, (DISTANCE,): "passing"}
    result = ask(scripted)
    assert not result.reproduced
    assert result.termination is InvestigationTermination.REPRODUCTION_FAILED
    assert len(scripted.requests) == 1
    assert not result.evidence
    assert {f.status for f in result.findings} == {INCONCLUSIVE}
    assert "did not repeat" in result.ambiguities[0]


def test_only_failed_runs_are_investigated(scripted: ScriptedSimulator) -> None:
    scripted.original = scripted.passing
    with pytest.raises(NotAFailureError):
        ask(scripted)
    assert scripted.requests == []


def test_a_run_that_is_not_isolated_stops_the_investigation(scripted: ScriptedSimulator) -> None:
    scripted.seed_shift = 1
    with pytest.raises(InterventionIsolationError, match="seed"):
        ask(scripted)


def test_the_original_run_is_not_modified(scripted: ScriptedSimulator) -> None:
    before = scripted.original.model_dump_json()
    ask(scripted, test_pairs=True)
    assert scripted.original.model_dump_json() == before


# Strategies.


def order(result: InvestigationResult) -> list[tuple[Component, ...]]:
    return [e.intervention.restore_nominal for e in result.experiments[1:]]


def test_strategies_change_the_order_and_not_the_findings(scripted: ScriptedSimulator) -> None:
    scripted.answers = {(DISTANCE,): "passing", tuple(Component): "passing"}
    guided = ask(scripted)
    assert order(guided) == [h.test_intervention().restore_nominal for h in guided.hypotheses]
    seeds = [
        ask(scripted, strategy=InvestigationStrategy.RANDOM, strategy_seed=s) for s in range(8)
    ]
    assert len({tuple(order(r)) for r in seeds}) > 1
    assert all(statuses(r) == statuses(guided) for r in seeds)


# Component repairs against environment changes.


def test_an_easier_environment_supports_no_component(scripted: ScriptedSimulator) -> None:
    scripted.answers = {None: "passing"}
    plain = ask(replace(scripted, requests=[]))
    result = ask(scripted, environment_changes=(GAP,))
    context = result.evidence[-1]
    assert context.purpose is ExperimentPurpose.ENVIRONMENT_CHANGE
    assert context.effect is EvidenceEffect.FAILURE_REMOVED
    assert statuses(result) == statuses(plain)
    assert result.conclusion is plain.conclusion is Conclusion.SCENARIO_DIFFICULTY
    assert any("supports no component" in note for note in result.ambiguities)


def test_environment_changes_touch_the_traffic_only() -> None:
    base = scenario("emergency_braking")
    farther = changed_scenario(base, GAP)
    for before, after in zip(base.actors, farther.actors, strict=True):
        moved = after.vehicle.initial_position_m - before.vehicle.initial_position_m
        assert moved == pytest.approx(20.0)
    softer = changed_scenario(
        base, EnvironmentChange(kind=EnvironmentChangeKind.GENTLER_BRAKING, braking_scale=0.75)
    )
    assert softer.events != base.events
    for changed in (farther, softer):
        for name in ("ego", "controller", "simulation", "safety_requirements"):
            assert getattr(changed, name) == getattr(base, name)
    assert base == scenario("emergency_braking")


def test_an_environment_change_without_effect_is_reported(scripted: ScriptedSimulator) -> None:
    simulator = replace(
        scripted,
        base=scenario("cut_in_close"),
        original=cached_real("cut_in_close", NOMINAL)[1],
    )
    change = EnvironmentChange(kind=EnvironmentChangeKind.GENTLER_BRAKING, braking_scale=0.5)
    result = ask(simulator, environment_changes=(change,))
    assert any("alters nothing" in note for note in result.ambiguities)
    assert all(e.purpose is not ExperimentPurpose.ENVIRONMENT_CHANGE for e in result.experiments)


@pytest.mark.parametrize(
    "values",
    [
        {"kind": "larger_initial_gap"},
        {"kind": "larger_initial_gap", "gap_increase_m": 5.0, "braking_scale": 0.5},
        {"kind": "gentler_braking", "gap_increase_m": 5.0},
        {"kind": "gentler_braking", "braking_scale": 1.0},
    ],
)
def test_an_environment_change_needs_its_own_parameter(values: dict[str, Any]) -> None:
    with pytest.raises(ValidationError):
        EnvironmentChange.model_validate_json(json.dumps(values))


# Evidence rule and consistency.


def summary(**changes: Any) -> RunSummary:
    values: dict[str, Any] = {
        "run_id": "r",
        "scenario_hash": "0" * 64,
        "seed": 1,
        "verdict": Verdict.FAIL,
        "failure_mode": FailureMode.DISTANCE_VIOLATION,
        "violated_requirement_ids": ("SR-001", "SR-002"),
        "first_violation_time_s": 5.0,
        "collision_time_s": None,
        "telemetry_digest": "a" * 64,
        "min_observed_distance_m": None,
        "min_perceived_ttc_s": None,
        "peak_deceleration_mps2": None,
        "final_speed_mps": None,
        "first_aeb_time_s": None,
    }
    return RunSummary(**{**values, **changes})


PASSED: dict[str, Any] = {
    "verdict": Verdict.PASS,
    "failure_mode": None,
    "violated_requirement_ids": (),
    "first_violation_time_s": None,
}
MILDER = FailureMode.JERK_VIOLATION
WORSE = FailureMode.COLLISION


@pytest.mark.parametrize(
    ("changes", "effect"),
    [
        (PASSED, EvidenceEffect.FAILURE_REMOVED),
        ({}, EvidenceEffect.FAILURE_REMAINS),
        ({"telemetry_digest": "a" * 64}, EvidenceEffect.NO_CHANGE),
        ({"first_violation_time_s": 5.4}, EvidenceEffect.FAILURE_REMAINS),
        ({"first_violation_time_s": 5.5}, EvidenceEffect.FAILURE_REDUCED),
        ({"first_violation_time_s": 1.0}, EvidenceEffect.FAILURE_REMAINS),
        ({"failure_mode": MILDER}, EvidenceEffect.FAILURE_REDUCED),
        ({"failure_mode": WORSE}, EvidenceEffect.FAILURE_REMAINS),
        ({"violated_requirement_ids": ("SR-001",)}, EvidenceEffect.FAILURE_REDUCED),
        ({"violated_requirement_ids": ("SR-001", "SR-003")}, EvidenceEffect.FAILURE_CHANGED),
        (
            {"violated_requirement_ids": ("SR-001",), "failure_mode": WORSE},
            EvidenceEffect.FAILURE_CHANGED,
        ),
        ({**PASSED, "verdict": Verdict.INVALID}, EvidenceEffect.UNUSABLE),
    ],
)
def test_effect_rule(changes: dict[str, Any], effect: EvidenceEffect) -> None:
    assert effect_of(summary(), summary(**{"telemetry_digest": "b" * 64, **changes})) is effect


def test_effect_needs_a_failed_original() -> None:
    with pytest.raises(ValueError, match="did not fail"):
        effect_of(summary(**PASSED), summary())


def _set(path: tuple[str | int, ...], value: Any) -> Callable[[Any], None]:
    def change(data: Any) -> None:
        for key in path[:-1]:
            data = data[key]
        data[path[-1]] = value

    return change


@pytest.mark.parametrize(
    "change",
    [
        _set(("findings", 1, "status"), "supported_contributing_factor"),
        _set(("findings", 0, "status"), "not_supported"),
        _set(("findings", 1, "run_ids"), ["original"]),
        _set(("findings", 1, "tested"), False),
        _set(("evidence", 1, "effect"), "failure_removed"),
        _set(("evidence", 0, "resolved_requirement_ids"), []),
        _set(("evidence", 0, "hypothesis_id"), "h2"),
        _set(("evidence", 0, "counterfactual", "seed"), 7),
        _set(("evidence", 0, "original", "collision_time_s"), 1.0),
        _set(("evidence", 0, "experiment_id"), "other"),
        _set(("experiments", 1, "intervention", "restore_nominal"), ["brake_actuation"]),
        _set(("experiments", 0, "original_run_id"), "other"),
        _set(("conclusion",), "inconclusive"),
        _set(("reproduced",), False),
        _set(("simulations_used",), 4),
        _set(("config", "max_simulations"), 4),
        lambda data: data["evidence"].pop(),
        lambda data: data["findings"].pop(),
        lambda data: data["lineage"].pop(),
        lambda data: data["experiments"].pop(0),
    ],
)
def test_a_record_that_contradicts_its_evidence_is_rejected(
    change: Callable[[Any], None],
) -> None:
    result = cached_real("stop_and_go", BIAS)[0].result
    data = json.loads(result.model_dump_json())
    InvestigationResult.model_validate_json(json.dumps(data))
    change(data)
    with pytest.raises(ValidationError):
        InvestigationResult.model_validate_json(json.dumps(data))


def test_a_supported_finding_rests_on_a_real_passing_run() -> None:
    outcome, _, hidden = cached_real("stop_and_go", BIAS)
    evaluations = {e.run_id: e for e in hidden.evaluations}
    assert set(evaluations) == {"original", *outcome.runs}
    for item in outcome.result.evidence:
        run_id = item.counterfactual.run_id
        assert item.counterfactual == summarise(run_id, outcome.runs[run_id])
        assert evaluations[run_id].verdict is item.counterfactual.verdict


# Hypotheses.


def test_every_component_is_a_hypothesis_even_without_suspicion() -> None:
    passing = next(
        r for r in cached_real("stop_and_go", BIAS)[0].runs.values() if r.verdict is Verdict.PASS
    )
    assert passing.result is not None
    hypotheses = generate_hypotheses(passing.result, 0.1)
    assert {h.components for h in hypotheses} == {(c,) for c in Component} | {()}
    assert all(h.suspicion < 0.5 for h in hypotheses if h.components)
    assert not any(i.suspicious for h in hypotheses for i in h.indicators)
    assert len(generate_hypotheses(passing.result, 0.1, scenario_difficulty=False)) == 3


@pytest.mark.parametrize(
    ("kind", "components"),
    [
        (HypothesisKind.COMPONENT, ()),
        (HypothesisKind.COMPONENT_PAIR, (BRAKE,)),
        (HypothesisKind.COMPONENT_PAIR, (SPEED, BRAKE)),
        (HypothesisKind.SCENARIO_DIFFICULTY, (BRAKE,)),
    ],
)
def test_a_hypothesis_needs_matching_components(
    kind: HypothesisKind, components: tuple[Component, ...]
) -> None:
    with pytest.raises(ValidationError):
        Hypothesis(
            hypothesis_id="h1", kind=kind, components=components, statement="x", suspicion=0.0
        )


# Storage, stored originals and the command.


def _digests(root: Path) -> dict[str, str]:
    return {
        p.relative_to(root).as_posix(): hashlib.sha256(p.read_bytes()).hexdigest()
        for p in sorted(root.rglob("*"))
        if p.is_file()
    }


def _failed_run(store: Path) -> str:
    with PublicStore(store, read_only=True) as public:
        return next(r for r in public.run_ids() if public.run_row(r)["verdict"] == "fail")


def test_saved_investigations_record_the_lineage(tmp_path: Path) -> None:
    outcome, original, hidden = cached_real("stop_and_go", BIAS)
    root = save_investigation(tmp_path, outcome, original, hidden)
    assert load_investigation(root) == (outcome.result, hidden)
    result = outcome.result
    with PublicStore(root, read_only=True) as public:
        assert public.counterfactual_experiments(result.investigation_id) == list(
            result.experiments
        )
        assert public.run_ids() == sorted(["original", *outcome.runs])
        assert len(public.investigations("original")) == len(result.hypotheses)
        for link in result.lineage:
            assert link.parent_run_id == "original"
            assert public.load_result(link.child_run_id) == outcome.runs[link.child_run_id].result
    public_text = "".join(
        p.read_text("utf-8").lower()
        for p in (root / "public").iterdir()
        if p.suffix in (".json", ".md")
    )
    assert not [word for word in HIDDEN_WORDS if word in public_text]


def test_real_stored_run_is_investigated_and_its_store_stays_untouched(tmp_path: Path) -> None:
    store = tmp_path / "store"
    shutil.copytree(SAMPLE, store)
    before = _digests(store)
    setup, original, evaluation = stored_run(store, _failed_run(store))
    with HighwayEnvBackend() as backend:
        outcome, _, hidden = run_investigation(
            setup,
            backend,
            InvestigationConfig(),
            original=(original, evaluation),
            created_at_utc=CREATED,
        )
    save_investigation(tmp_path / "out", outcome, original, hidden)
    assert outcome.result.reproduced
    assert _digests(store) == before


def test_command_investigates_and_reuses_a_stored_result(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    arguments = [
        "investigate",
        str(SCENARIO_DIR / "stop_and_go.json"),
        "--fault",
        str(FAULT_DIR / "distance_observation_bias.json"),
        "--output",
        str(tmp_path),
    ]
    assert cli.main([*arguments, "--larger-gap", "20"]) == cli.EXIT_OK
    out = capsys.readouterr().out
    assert "distance_sensing" in out
    assert "SUPPORTED" in out
    assert "environment: initial gaps +20 m" in out
    assert "stored result" not in out
    folder = next(tmp_path.iterdir())
    before = _digests(folder)
    assert cli.main([*arguments, "--larger-gap", "20"]) == cli.EXIT_OK
    assert "stored result" in capsys.readouterr().out
    assert _digests(folder) == before
    assert cli.main([*arguments, "--budget", "2", "--strategy", "random"]) == cli.EXIT_OK
    assert "budget_exhausted" in capsys.readouterr().out
    assert len(list(tmp_path.iterdir())) == 2


def test_command_investigates_a_stored_run(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    run_id = _failed_run(SAMPLE)
    arguments = ["investigate", "--store", str(SAMPLE), "--run", run_id, "--output", str(tmp_path)]
    assert cli.main(arguments) == cli.EXIT_OK
    out = capsys.readouterr().out
    assert run_id in out
    assert "yes, bit for bit" in out


def test_command_reports_unusable_input(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    passing = str(SCENARIO_DIR / "stop_and_go.json")
    bias = str(FAULT_DIR / "distance_observation_bias.json")
    for arguments, message in (
        ([], "either a scenario file"),
        ([passing, "--store", str(SAMPLE)], "either a scenario file"),
        ([passing], "only failed runs can be investigated; the verdict is PASS"),
        ([str(tmp_path / "none.json")], "file not found"),
        ([passing, "--fault", bias, "--budget", "0"], "invalid input"),
        ([passing, "--fault", bias, "--fault", bias], "at most once"),
        (["--store", str(tmp_path / "none"), "--run", "x"], "no experiment store"),
        (["--store", str(SAMPLE), "--run", "nope"], "holds no run"),
    ):
        code = cli.main(["investigate", *arguments, "--output", str(tmp_path / "out")])
        assert code == cli.EXIT_INVALID_INPUT, arguments
        assert message in capsys.readouterr().err
    assert not (tmp_path / "out").exists()


def test_demonstration_report_is_up_to_date() -> None:
    module = runpy.run_path(str(REPO_ROOT / "examples" / "counterfactual_demo.py"))
    text = module["report"](module["run_cases"](), module["simulations_to_support"]())
    assert text == (REPO_ROOT / "docs" / "counterfactual_demo.md").read_text(encoding="utf-8"), (
        "stale; run: uv run python examples/counterfactual_demo.py docs/counterfactual_demo.md"
    )
