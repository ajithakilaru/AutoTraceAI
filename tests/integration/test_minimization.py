"""Scenario minimization: algorithm, preservation, dependencies, budget, claims and command.

Tests named ``real`` run HighwayEnv. The others use a simulator that decides by a rule on the
scenario and answers with edited copies of one real run, to reach situations that the real
simulator does not produce on demand.
"""

import functools
import itertools
import json
import random
import runpy
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import pytest
from pydantic import ValidationError

from autotrace_ai import cli
from autotrace_ai.counterfactual.engine import NotAFailureError
from autotrace_ai.faults.counterfactual import observe_original
from autotrace_ai.faults.minimization import (
    export_scenario,
    load_minimization,
    run_minimization,
    save_minimization,
)
from autotrace_ai.ground_truth import FaultConfig, FaultType
from autotrace_ai.ground_truth.investigation import HiddenSetup
from autotrace_ai.ground_truth.minimization import MinimizationGroundTruth
from autotrace_ai.minimization.ddmin import ddmin
from autotrace_ai.minimization.engine import MinimizationOutcome, minimize
from autotrace_ai.minimization.numbers import MAX_SHIFT, roundings, significant_digits
from autotrace_ai.minimization.predicate import differences
from autotrace_ai.minimization.reductions import (
    InvalidCandidateError,
    build,
    event_element,
    protected_elements,
)
from autotrace_ai.minimization.report import render_report
from autotrace_ai.schemas import (
    AttemptOutcome,
    FailureMode,
    FailureSignature,
    Intervention,
    MinimizationConfig,
    MinimizationPhase,
    MinimizationResult,
    MinimizationStatus,
    ObservedRun,
    ScenarioConfig,
    SignatureEventKind,
    Verdict,
    load_scenario,
)
from autotrace_ai.simulation.highway_env_backend import HighwayEnvBackend
from autotrace_ai.storage.public import PublicStore
from tests.conftest import FAULT_DIR, REPO_ROOT, SCENARIO_DIR

CREATED = datetime(2026, 1, 1, tzinfo=UTC)
NOMINAL = FaultConfig(fault_type=FaultType.NOMINAL)
BIAS = FaultConfig(fault_type=FaultType.DISTANCE_OBSERVATION_BIAS, bias_m=8.0)

Minimized = tuple[MinimizationOutcome, ObservedRun, MinimizationGroundTruth]


def scenario(name: str) -> ScenarioConfig:
    return load_scenario(SCENARIO_DIR / f"{name}.json")


@functools.cache
def real(name: str, fault: FaultConfig, **settings: Any) -> Minimized:
    with HighwayEnvBackend() as backend:
        return run_minimization(
            HiddenSetup(scenario=scenario(name), faults=(fault,)),
            backend,
            MinimizationConfig(**settings),
            created_at_utc=CREATED,
        )


def irrelevant() -> Minimized:
    return real("stop_and_go_traffic", BIAS)


def one_matters() -> Minimized:
    return real("cut_in_dense_traffic", NOMINAL, simplify_numbers=True)


# Delta debugging.


@pytest.mark.parametrize("needed", [(), (0,), (7,), (2, 5), (0, 1, 6, 7), tuple(range(8))])
def test_ddmin_finds_the_needed_items(needed: tuple[int, ...]) -> None:
    assert ddmin(range(8), lambda kept: set(needed) <= set(kept)) == list(needed)


def test_ddmin_is_one_minimal_for_arbitrary_predicates() -> None:
    rng = random.Random(3)
    for _ in range(200):
        items = tuple(range(rng.randint(1, 7)))
        subsets = [s for n in range(len(items)) for s in itertools.combinations(items, n)]
        failing = {s for s in subsets if rng.random() < 0.3} | {items}
        result = tuple(ddmin(items, lambda kept, failing=failing: tuple(kept) in failing))  # type: ignore[misc]
        assert result in failing
        for item in result:
            assert tuple(i for i in result if i != item) not in failing


# Real failures with background traffic.


def test_real_irrelevant_traffic_is_removed() -> None:
    result = irrelevant()[0].result
    assert result.status is MinimizationStatus.ONE_MINIMAL
    small = result.minimized_scenario
    assert [a.actor_id for a in small.actors] == ["lead"]
    assert [e.start_time_s for e in small.events] == [3.0, 10.0]  # the type needs the second
    assert small.lane_count == 1
    assert small.simulation.duration_s < result.original_scenario.simulation.duration_s
    assert result.minimized_complexity.total < result.original_complexity.total


def test_real_background_vehicle_that_matters_is_kept() -> None:
    result = one_matters()[0].result
    assert result.status is MinimizationStatus.ONE_MINIMAL
    assert {a.actor_id for a in result.minimized_scenario.actors} == {"bg_slow", "cut_in_vehicle"}
    assert "actor:bg_slow" in result.remaining_elements


def test_real_rounding_never_turns_the_failure_into_another() -> None:
    result = one_matters()[0].result
    numbers = [a for a in result.attempts if a.phase is MinimizationPhase.NUMBERS]
    assert any(a.outcome is AttemptOutcome.ACCEPTED for a in numbers)
    assert any("the failure mode is collision" in " ".join(a.reasons) for a in numbers)
    assert result.minimized_run.failure_mode is FailureMode.TIME_HEADWAY_VIOLATION


@pytest.mark.parametrize("case", [irrelevant, one_matters])
def test_real_test_subject_method_and_defect_never_change(case: Callable[[], Minimized]) -> None:
    outcome, _, hidden = case()
    base = outcome.result.original_scenario
    for candidate in outcome.scenarios.values():
        for name in ("ego", "controller", "safety_requirements", "scenario_type"):
            assert getattr(candidate, name) == getattr(base, name)
        assert candidate.simulation.seed == base.simulation.seed
        assert candidate.simulation.time_step_s == base.simulation.time_step_s
        assert candidate.simulation.control_period_s == base.simulation.control_period_s
    assert hidden.setup.scenario == base
    assert len(hidden.evaluations) == len(outcome.runs) + 1


def test_real_exported_scenario_fails_the_same_way_with_the_same_defect(tmp_path: Path) -> None:
    result = irrelevant()[0].result
    path = tmp_path / "new" / "small.json"
    export_scenario(result.minimized_scenario, path)
    small = load_scenario(path)
    assert small.scenario_hash() == result.minimized_run.scenario_hash
    with HighwayEnvBackend() as backend:
        run, _ = observe_original(HiddenSetup(scenario=small, faults=(BIAS,)), backend)
        healthy, _ = observe_original(HiddenSetup(scenario=small, faults=(NOMINAL,)), backend)
    assert differences(result.criterion, run) == ()
    assert healthy.verdict is Verdict.PASS  # the defect is still what makes it fail


def test_real_minimization_is_deterministic_and_leaves_the_original_alone() -> None:
    before = scenario("stop_and_go_traffic")
    outcome, original, _ = irrelevant()
    text = original.model_dump_json()
    again = real.__wrapped__("stop_and_go_traffic", BIAS)[0]
    assert again.result == outcome.result
    assert original.model_dump_json() == text
    assert outcome.result.original_scenario == before


def test_a_scenario_too_short_for_the_defect_is_not_judged() -> None:
    late = FaultConfig(
        fault_type=FaultType.BRAKING_RESPONSE_DELAY, delay_s=1.0, activation_time_s=8.0
    )
    result = real("cut_in_close", late)[0].result
    unresolved = [a for a in result.attempts if a.outcome is AttemptOutcome.UNRESOLVED]
    assert unresolved
    assert "too short" in unresolved[0].reasons[0]
    assert result.status is MinimizationStatus.LOCALLY_MINIMIZED
    assert result.minimized_scenario.simulation.duration_s > 8.0


# A simulator that decides by a rule.

Rule = Callable[[ScenarioConfig], str]


@dataclass
class RuleSimulator:
    """Answers with the original failure or a variant of it, as ``rule`` says."""

    rule: Rule
    original: ObservedRun = field(default_factory=lambda: irrelevant()[1])
    requested: list[ScenarioConfig] = field(default_factory=list)

    def run(
        self, scenario: ScenarioConfig, intervention: Intervention, *, run_id: str
    ) -> ObservedRun:
        assert intervention == Intervention()
        self.requested.append(scenario)
        return variant(self.original, self.rule(scenario), scenario, run_id)


def _with_actor(signature: FailureSignature, actor_id: str) -> FailureSignature:
    lead = signature.affected_actor_id
    return signature.model_copy(
        update={
            "affected_actor_id": actor_id,
            "event_pattern": tuple(
                e.model_copy(update={"actor_id": actor_id})
                if e.actor_id == lead and e.kind is not SignatureEventKind.SCENARIO_EVENT
                else e
                for e in signature.event_pattern
            ),
        }
    )


def _shifted(signature: FailureSignature, shift_s: float, *, trigger: bool) -> FailureSignature:
    return signature.model_copy(
        update={
            "event_pattern": tuple(
                e.model_copy(update={"time_s": e.time_s + shift_s})
                if trigger or e.kind is not SignatureEventKind.SCENARIO_EVENT
                else e
                for e in signature.event_pattern
            )
        }
    )


def variant(original: ObservedRun, kind: str, base: ScenarioConfig, run_id: str) -> ObservedRun:
    assert original.result is not None
    assert original.signature is not None
    signature: FailureSignature | None = original.signature
    if kind == "invalid":
        return ObservedRun(result=None, verdict=Verdict.INVALID, error="simulator crashed")
    metadata = original.result.metadata.model_copy(
        update={"run_id": run_id, "scenario_hash": base.scenario_hash()}
    )
    result = original.result.model_copy(update={"metadata": metadata})
    if kind == "pass":
        return ObservedRun(result=result, verdict=Verdict.PASS)
    if kind == "other_vehicle":
        signature = _with_actor(original.signature, "bg_l1_0")
    elif kind == "later":
        signature = _shifted(original.signature, 0.6, trigger=False)
    elif kind == "slightly_later":
        signature = _shifted(original.signature, 0.4, trigger=False)
    elif kind == "other_episode":
        signature = _shifted(original.signature, 15.0, trigger=True)
    elif kind == "more_violations":
        events = original.signature.event_pattern
        extra = next(e for e in events if e.requirement_id == "SR-003").model_copy(
            update={"requirement_id": "SR-002", "detail": "min_time_to_collision"}
        )
        signature = original.signature.model_copy(
            update={
                "violated_requirement_ids": ("SR-001", "SR-002", "SR-003"),
                "event_pattern": tuple(sorted((*events, extra), key=lambda e: e.time_s)),
            }
        )
    elif kind == "fewer_violations":
        signature = original.signature.model_copy(
            update={
                "violated_requirement_ids": ("SR-001",),
                "event_pattern": tuple(
                    e for e in original.signature.event_pattern if e.requirement_id != "SR-003"
                ),
            }
        )
    elif kind == "braked_first":
        events = original.signature.event_pattern
        braking = events[-1].model_copy(
            update={"kind": SignatureEventKind.AEB_ACTIVATED, "actor_id": None}
        )
        signature = original.signature.model_copy(
            update={"event_pattern": (*events[:-2], braking, *events[-2:])}
        )
    else:
        assert kind == "same"
    return ObservedRun(result=result, verdict=Verdict.FAIL, signature=signature)


def ids(base: ScenarioConfig) -> set[str]:
    return {a.actor_id for a in base.actors}


def search(rule: Rule, **settings: Any) -> tuple[MinimizationResult, RuleSimulator]:
    simulator = RuleSimulator(rule)
    outcome = minimize(
        scenario("stop_and_go_traffic"),
        simulator.original,
        simulator,
        MinimizationConfig(**settings),
        created_at_utc=CREATED,
    )
    return outcome.result, simulator


def needs(*needed: str, otherwise: str = "pass") -> Rule:
    return lambda base: "same" if set(needed) <= ids(base) else otherwise


# Changed failure signatures.

CHANGED = [
    "pass",
    "other_vehicle",
    "later",
    "other_episode",
    "more_violations",
    "fewer_violations",
    "braked_first",
]


@pytest.mark.parametrize("kind", CHANGED)
def test_a_changed_failure_is_never_accepted(kind: str) -> None:
    whole = scenario("stop_and_go_traffic").scenario_hash()
    result, _ = search(lambda base: "same" if base.scenario_hash() == whole else kind)
    assert result.minimized_scenario == result.original_scenario
    assert result.minimized_run.failure_mode is FailureMode.COLLISION
    assert all(a.outcome is not AttemptOutcome.ACCEPTED for a in result.attempts)
    assert result.status is MinimizationStatus.ONE_MINIMAL


def test_an_unrelated_collision_is_named_as_the_reason() -> None:
    result, _ = search(needs("bg_l1_2", otherwise="other_vehicle"))
    assert ids(result.minimized_scenario) == {"lead", "bg_l1_2"}
    reasons = [" ".join(a.reasons) for a in result.attempts]
    assert any("the affected actor is bg_l1_0 instead of lead" in r for r in reasons)


def test_a_small_shift_in_time_is_tolerated_up_to_the_limit() -> None:
    whole = scenario("stop_and_go_traffic").scenario_hash()

    def rule(base: ScenarioConfig) -> str:
        return "same" if base.scenario_hash() == whole else "slightly_later"

    assert ids(search(rule)[0].minimized_scenario) == {"lead"}
    strict, _ = search(rule, timing_tolerance_s=0.3)
    assert strict.minimized_scenario == strict.original_scenario


def test_the_criterion_describes_the_original_failure() -> None:
    criterion = irrelevant()[0].result.criterion
    assert criterion.failure_mode is FailureMode.COLLISION
    assert criterion.affected_actor_id == "lead"
    assert criterion.trigger is not None
    assert criterion.trigger.time_s == pytest.approx(3.0)
    assert criterion.event_sequence == (
        "requirement_violation:SR-003:lead",
        "requirement_violation:SR-001:lead",
        "collision:lead",
    )


# Dependencies and protection.


def test_an_actor_takes_its_events_and_settings_along() -> None:
    base = scenario("stop_and_go_traffic")
    candidate = build(base, {"actor:bg_truck"}, {}, (), 9.0)
    assert "event:bg_truck:speed_change@9.0" in candidate.removed
    assert "config:bg_truck.length_m" in candidate.removed
    assert all(e.actor_id != "bg_truck" for e in candidate.scenario.events)
    result, _ = search(needs("bg_l2_1"))
    first = next(a for a in result.attempts if "actor:bg_truck" in a.elements)
    assert "event:bg_truck:speed_change@9.0" in first.dependent_elements


def _with_events(base: ScenarioConfig, *events: dict[str, Any]) -> ScenarioConfig:
    data = base.model_dump(mode="json")
    data["events"] += events
    return ScenarioConfig.model_validate(data)


def test_events_that_depend_on_a_removed_event_go_with_it() -> None:
    lane = {"event_type": "lane_change", "actor_id": "bg_l2_2", "duration_s": 2.0}
    base = _with_events(
        scenario("stop_and_go_traffic"), {**lane, "start_time_s": 20.0, "target_lane_index": 2}
    )
    first = next(e for e in base.events if e.actor_id == "bg_l2_2")
    candidate = build(base, {event_element(first)}, {}, (), 9.0)
    assert "event:bg_l2_2:lane_change@20.0" in candidate.removed
    with pytest.raises(InvalidCandidateError, match="protected"):
        build(base, {event_element(first)}, {}, ("event:bg_l2_2:lane_change@20.0",), 9.0)


def test_principal_affected_and_triggering_elements_are_protected() -> None:
    result = irrelevant()[0].result
    assert result.protected_elements == ("actor:lead", "event:lead:speed_change@3.0")
    base = scenario("cut_in_dense_traffic")
    other = result.criterion.model_copy(update={"affected_actor_id": "bg_slow", "trigger": None})
    assert protected_elements(base, other) == ("actor:bg_slow", "actor:cut_in_vehicle")
    for element in result.protected_elements:
        with pytest.raises(InvalidCandidateError, match="protected"):
            build(result.original_scenario, {element}, {}, result.protected_elements, 9.0)


def test_removing_a_lane_removes_the_lanes_beyond_it() -> None:
    base = scenario("stop_and_go")
    wide = ScenarioConfig.model_validate({**base.model_dump(mode="json"), "lane_count": 4})
    candidate = build(wide, {"config:lane_2"}, {}, (), 9.0)
    assert candidate.scenario.lane_count == 2
    assert "config:lane_3" in candidate.removed


# Invalid candidates.


def test_invalid_candidates_are_recorded_and_never_executed() -> None:
    result, simulator = search(needs("bg_l2_1"))
    invalid = [a for a in result.attempts if a.outcome is AttemptOutcome.REJECTED_INVALID]
    assert invalid
    assert all(a.run_id is None and a.reasons for a in invalid)
    assert any("already" in r or "lane 2" in r for a in invalid for r in a.reasons)
    requested = [s.scenario_hash() for s in simulator.requested]
    executed = {a.candidate_scenario_hash for a in result.attempts if a.run_id is not None}
    assert set(requested) == executed | {result.original_scenario.scenario_hash()}


def test_a_candidate_in_which_traffic_would_collide_is_invalid() -> None:
    base = scenario("cut_in_dense_traffic")
    event = "event:cut_in_vehicle:speed_change@12.0"
    with pytest.raises(InvalidCandidateError, match="not feasible"):
        build(base, {"event:bg_slow:speed_change@14.0", event}, {}, (), 20.0)


@pytest.mark.parametrize("needed", [("bg_l1_1", "bg_l2_1"), ("bg_truck", "bg_l1_3")])
def test_equal_candidates_are_simulated_once(needed: tuple[str, ...]) -> None:
    result, simulator = search(needs(*needed))
    requested = [s.scenario_hash() for s in simulator.requested]
    assert len(requested) == len(set(requested)) == result.simulations_used
    assert any(a.reused_run for a in result.attempts)


# Hierarchy.


def test_groups_of_actors_are_tried_before_single_ones() -> None:
    result, _ = search(needs("bg_l2_1"))
    actors = [a for a in result.attempts if a.phase is MinimizationPhase.ACTORS]
    assert len(actors[0].elements) == 8
    whole_lane = {f"actor:bg_l1_{i}" for i in range(4)}
    accepted = [set(a.elements) for a in actors if a.outcome is AttemptOutcome.ACCEPTED]
    assert whole_lane in accepted
    assert ids(result.minimized_scenario) == {"lead", "bg_l2_1"}
    assert result.status is MinimizationStatus.ONE_MINIMAL


@pytest.mark.parametrize(
    "needed", [("bg_l1_0",), ("bg_l1_0", "bg_truck"), ("bg_l1_1", "bg_l1_3", "bg_l2_0")]
)
def test_exactly_the_needed_actors_stay(needed: tuple[str, ...]) -> None:
    result, _ = search(needs(*needed))
    assert ids(result.minimized_scenario) == {"lead", *needed}
    assert result.status is MinimizationStatus.ONE_MINIMAL


def test_a_removal_that_enables_an_earlier_one_is_found() -> None:
    """The actor can go only once the event of another actor is gone."""

    def rule(base: ScenarioConfig) -> str:
        blocked = any(e.start_time_s == 25.0 for e in base.events)
        return "pass" if blocked and "bg_l2_1" not in ids(base) else "same"

    result, _ = search(rule)
    assert ids(result.minimized_scenario) == {"lead"}
    assert result.status is MinimizationStatus.ONE_MINIMAL


# Budget and status.


@pytest.mark.parametrize("budget", [1, 2, 5])
def test_an_exhausted_budget_gives_an_incomplete_but_failing_result(budget: int) -> None:
    result, simulator = search(needs("bg_l1_1", "bg_l2_1"), max_simulations=budget)
    assert len(simulator.requested) == result.simulations_used == budget
    assert result.budget_exhausted
    assert result.status is MinimizationStatus.INCOMPLETE_BUDGET
    assert {"bg_l1_1", "bg_l2_1"} <= ids(result.minimized_scenario)
    assert result.minimized_run.verdict is Verdict.FAIL
    assert "budget ran out" in render_report(result)


def test_unresolved_runs_prevent_a_claim_of_one_minimality() -> None:
    result, _ = search(needs("bg_l2_1", otherwise="invalid"))
    assert ids(result.minimized_scenario) == {"lead", "bg_l2_1"}
    assert result.status is MinimizationStatus.LOCALLY_MINIMIZED
    assert "not shown to be 1-minimal" in render_report(result)


def test_nothing_is_simplified_if_the_failure_does_not_repeat() -> None:
    result, simulator = search(lambda base: "pass")
    assert not result.reproduced
    assert result.status is MinimizationStatus.NOT_REPRODUCED
    assert result.minimized_scenario == result.original_scenario
    assert len(simulator.requested) == 1


def test_a_passing_run_cannot_be_minimized() -> None:
    base = scenario("stop_and_go_traffic")
    passed = variant(irrelevant()[1], "pass", base, "original")
    with pytest.raises(NotAFailureError, match="verdict is pass"):
        minimize(
            base,
            passed,
            RuleSimulator(needs()),
            MinimizationConfig(),
            created_at_utc=CREATED,
        )


def _edited(result: MinimizationResult, edit: Callable[[dict[str, Any]], None]) -> None:
    data = json.loads(result.model_dump_json())
    edit(data)
    MinimizationResult.model_validate_json(json.dumps(data))


def test_claims_that_do_not_follow_from_the_attempts_are_rejected() -> None:
    proven = one_matters()[0].result
    _edited(proven, lambda data: None)
    incomplete, _ = search(needs("bg_l1_1", "bg_l2_1"), max_simulations=3)

    def claim(data: dict[str, Any]) -> None:
        data["status"] = "one_minimal"

    def drop_last(data: dict[str, Any]) -> None:
        data["attempts"].pop()

    def drop_accepted(data: dict[str, Any]) -> None:
        data["attempts"] = [a for a in data["attempts"] if a["outcome"] != "accepted"]

    def flatter(data: dict[str, Any]) -> None:
        data["minimized_complexity"]["events"] = 0

    for result, edit, message in (
        (incomplete, claim, "does not follow"),
        (proven, drop_last, "does not follow"),
        (proven, drop_accepted, "does not start from|do not lead"),
        (proven, flatter, "complexity"),
    ):
        with pytest.raises(ValidationError, match=message):
            _edited(result, edit)


# Numbers.


def test_roundings_are_simpler_and_bounded() -> None:
    assert roundings(21.4, "m") == (20.0, 21.0)
    assert roundings(19.2, "m/s") == (20.0, 19.0)
    assert roundings(25.0, "m/s") == ()  # 20 and 30 are too far
    assert roundings(0.0, "m") == roundings(3.0, "s") == ()
    rng = random.Random(1)
    for unit, limit in MAX_SHIFT.items():
        for _ in range(100):
            value = round(rng.uniform(0.1, 200.0), rng.randint(0, 4))
            for simpler in roundings(value, unit):
                assert abs(simpler - value) <= limit
                assert significant_digits(simpler) < significant_digits(value)


def test_numbers_have_their_own_budget_and_stay_as_they_are_by_default() -> None:
    plain = real("cut_in_dense_traffic", NOMINAL)[0].result
    assert plain.numbers_complete is None
    assert all(a.phase is not MinimizationPhase.NUMBERS for a in plain.attempts)
    limited = real(
        "cut_in_dense_traffic", NOMINAL, simplify_numbers=True, max_numeric_simulations=2
    )[0].result
    runs = [a for a in limited.attempts if a.phase is MinimizationPhase.NUMBERS]
    assert len(runs) == 2
    assert limited.numbers_complete is False
    assert limited.status is MinimizationStatus.ONE_MINIMAL  # a claim about removals only


# Storage and the command.


def test_saved_minimization_loads_and_keeps_the_defect_hidden(tmp_path: Path) -> None:
    outcome, original, hidden = irrelevant()
    root = save_minimization(tmp_path, outcome, original, hidden)
    assert load_minimization(root) == (outcome.result, hidden)
    exported = load_scenario(root / "public" / "minimized_scenario.json")
    assert exported == outcome.result.minimized_scenario
    with PublicStore(root, read_only=True) as public:
        assert public.run_ids() == sorted(["original", *outcome.runs])
        for attempt in outcome.result.attempts:
            if attempt.run_id is not None:
                stored = public.run_row(attempt.run_id)["scenario_hash"]
                assert stored == attempt.candidate_scenario_hash
    text = "".join(
        p.read_text("utf-8").lower()
        for p in (root / "public").iterdir()
        if p.suffix in (".json", ".md")
    )
    assert "bias" not in text
    assert "fault" not in text


def _command(tmp_path: Path, *extra: str) -> list[str]:
    fault = str(FAULT_DIR / "distance_observation_bias.json")
    path = str(SCENARIO_DIR / "stop_and_go_traffic.json")
    return ["minimize", path, "--fault", fault, "--output", str(tmp_path / "out"), *extra]


def test_command_minimizes_exports_and_reuses(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    target = tmp_path / "small.json"
    assert cli.main(_command(tmp_path, "--export", str(target))) == cli.EXIT_OK
    out = capsys.readouterr().out
    assert "one_minimal" in out
    assert "failure kept  : yes" in out
    assert "stored result" not in out
    assert load_scenario(target) == irrelevant()[0].result.minimized_scenario
    assert cli.main(_command(tmp_path)) == cli.EXIT_OK
    assert "stored result" in capsys.readouterr().out
    assert cli.main(_command(tmp_path, "--budget", "2")) == cli.EXIT_OK
    assert "incomplete_budget" in capsys.readouterr().out


def test_command_minimizes_a_stored_run(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    store = REPO_ROOT / "datasets" / "sample"
    with PublicStore(store, read_only=True) as public:
        run_id = next(r for r in public.run_ids() if public.run_row(r)["verdict"] == "fail")
    arguments = ["--store", str(store), "--run", run_id, "--output", str(tmp_path)]
    assert cli.main(["minimize", *arguments]) == cli.EXIT_OK
    out = capsys.readouterr().out
    assert run_id in out
    assert "one_minimal" in out


def test_command_reports_unusable_input(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    passing = str(SCENARIO_DIR / "stop_and_go.json")
    cases: Sequence[tuple[list[str], str]] = (
        (["minimize"], "either a scenario file"),
        (["minimize", passing], "only failed runs can be minimized; the verdict is PASS"),
        (["minimize", str(tmp_path / "none.json")], "file not found"),
        (_command(tmp_path, "--budget", "0"), "invalid input"),
    )
    for arguments, message in cases:
        assert cli.main(arguments) == cli.EXIT_INVALID_INPUT
        assert message in capsys.readouterr().err


def test_demonstration_report_is_up_to_date() -> None:
    module = runpy.run_path(str(REPO_ROOT / "examples" / "minimization_demo.py"))
    text = module["report"](module["run_cases"]())
    assert text == (REPO_ROOT / "docs" / "minimization_demo.md").read_text(encoding="utf-8"), (
        "stale; run: uv run python examples/minimization_demo.py docs/minimization_demo.md"
    )
