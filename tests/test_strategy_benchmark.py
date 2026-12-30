"""Tests of the benchmark that compares orders of counterfactual tests."""

from collections.abc import Sequence
from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest

from autotrace_ai.benchmarks import strategies
from autotrace_ai.benchmarks.strategies import (
    BEST_POSSIBLE,
    FIXED_ORDER,
    ML_DIAGNOSIS,
    ML_OUTCOME,
    RULE_GUIDED,
    RULES,
    TYPE_ORDER,
    best_possible,
    develop,
    interaction,
    learned_results,
    learning_curve,
    mean_tests,
    random_order,
    ranked,
    render_report,
    replay,
    rule_guided_scores,
    rule_results,
    unseen_types,
)
from autotrace_ai.benchmarks.strategy_cases import (
    CaseSet,
    StrategyCase,
    feature_table,
    fresh_cases,
    fresh_jobs,
    investigate_case,
)
from autotrace_ai.counterfactual.engine import investigate
from autotrace_ai.faults.counterfactual import HiddenRunSimulator, observe_original
from autotrace_ai.ground_truth.dataset import DatasetConfig
from autotrace_ai.hashing import model_hash
from autotrace_ai.schemas.dataset import PartitionName
from autotrace_ai.schemas.diagnosis import Mechanism
from autotrace_ai.schemas.investigation import (
    InvestigationConfig,
    InvestigationTermination,
)
from autotrace_ai.schemas.io import load_json
from autotrace_ai.schemas.safety import Verdict
from autotrace_ai.simulation.highway_env_backend import HighwayEnvBackend
from autotrace_ai.training.interventions import fit_ranker
from tests.conftest import REPO_ROOT

BRAKE, DISTANCE, SPEED, NONE = Mechanism
ORDER = (BRAKE, DISTANCE, SPEED, NONE)
PAIRS = ((BRAKE, DISTANCE), (BRAKE, SPEED), (DISTANCE, SPEED))
RECIPE = REPO_ROOT / "configs" / "datasets" / "strategy_test_v1.json"


def case(
    useful: Sequence[Mechanism] = (),
    pairs: Sequence[tuple[Mechanism, Mechanism]] = (),
    *,
    number: int = 0,
    kind: str = "cut_in",
    faults: int = 1,
    features: dict[str, float | None] | None = None,
) -> StrategyCase:
    return StrategyCase(
        case_id=f"c{number}",
        base_scenario_id=f"b{number // 2}",
        scenario_type=kind,
        fault_count=faults,
        features=features or {"signal": 0.0},
        suspicion={BRAKE: 0.6, DISTANCE: 0.7, SPEED: 0.1, NONE: 0.3},
        useful=tuple(useful),
        useful_pairs=tuple(pairs),
        simulations=5 if useful else 8,
    )


def learnable(count: int) -> list[StrategyCase]:
    """Cases whose useful test follows from one feature."""
    kinds = ("cut_in", "emergency_braking", "stop_and_go")
    rng = np.random.default_rng(1)
    cases = []
    for number in range(count):
        answer = ORDER[number % 4]
        features: dict[str, float | None] = {
            m.value: float(m is answer) + 0.01 * rng.normal() for m in ORDER
        }
        cases.append(case([answer], number=number, kind=kinds[number % 3], features=features))
    return cases


@pytest.mark.parametrize(
    ("useful", "pairs", "first", "last"),
    [
        ([BRAKE], [], 1, 1),
        ([DISTANCE, NONE], [], 2, 4),
        ([], [(BRAKE, SPEED)], 6, 6),
        ([], [], 7, None),
    ],
)
def test_replay_counts_tests_up_to_the_first_support(
    useful: list[Mechanism],
    pairs: list[tuple[Mechanism, Mechanism]],
    first: int,
    last: int | None,
) -> None:
    result = replay(case(useful, pairs), ORDER, PAIRS)
    assert result.tests == first
    explained = bool(useful or pairs)
    assert result.explained_within == tuple(float(explained and first <= b) for b in range(1, 8))
    assert result.all_within == tuple(float(last is not None and last <= b) for b in range(1, 8))


def test_random_order_is_the_exact_expectation() -> None:
    # The first of k useful tests among n has expected position (n + 1) / (k + 1).
    assert random_order(case([SPEED])).tests == pytest.approx(2.5)
    assert random_order(case([SPEED, BRAKE])).tests == pytest.approx(5 / 3)
    assert random_order(case([], [PAIRS[0]])).tests == pytest.approx(4 + 2)
    assert random_order(case()).tests == 7
    assert random_order(case([SPEED])).explained_within[0] == pytest.approx(0.25)


def test_best_possible_is_a_lower_bound() -> None:
    for item in (case([SPEED]), case([], [PAIRS[2]]), case(), case([BRAKE, NONE])):
        results = rule_results([item], [item])
        bound = results[BEST_POSSIBLE][item.case_id].tests
        assert all(own[item.case_id].tests >= bound for own in results.values())
    assert best_possible(case([], [PAIRS[2]])).tests == 5


def test_the_order_per_type_follows_the_training_outcomes() -> None:
    training = [case([SPEED], number=1), case([NONE], number=2, kind="stop_and_go")]
    results = rule_results([case([SPEED]), case([NONE], number=3, kind="stop_and_go")], training)
    assert [r.tests for r in results[TYPE_ORDER].values()] == [1, 1]


def test_ranker_learns_from_outcomes_and_rejects_other_partitions() -> None:
    training, held_out = learnable(80), [replace(c, case_id=f"x{c.case_id}") for c in learnable(8)]
    learned = learned_results(training, held_out, 1.0)
    assert mean_tests(learned, held_out) == 1.0
    useful = {c.case_id: c.useful for c in training}
    table = feature_table(training, PartitionName.DEVELOPMENT)
    first_base = table["base_scenario_id"] == "b0"
    table.loc[first_base, "partition"] = PartitionName.EVALUATION.value
    with pytest.raises(ValueError, match="development failures only"):
        fit_ranker(table, useful, 1.0)


def test_the_fault_count_never_reaches_a_model() -> None:
    table = feature_table(learnable(4), PartitionName.EVALUATION)
    assert not [c for c in table.columns if "fault" in c or "useful" in c]


def test_the_report_answers_every_question(monkeypatch: pytest.MonkeyPatch) -> None:
    key = {"source": "s", "package_version": "v", "feature_spec_hash": "f"}
    training = CaseSet(key, 200, tuple(learnable(80)))
    double = [case([], [PAIRS[0]], number=n, faults=2) for n in (90, 91)]
    filled = [replace(c, features=dict.fromkeys(map(str, ORDER), 0.0)) for c in double]
    test = CaseSet(
        key, 60, (*(replace(c, case_id=f"x{c.case_id}") for c in learnable(24)), *filled)
    )
    monkeypatch.setattr(
        strategies,
        "diagnosis_model_results",
        lambda cases, model: {c.case_id: ranked(c, rule_guided_scores(c)) for c in cases},
    )
    benchmark = strategies.run_benchmark(training, test, None)  # type: ignore[arg-type]
    assert benchmark.development.reference in RULES
    assert set(benchmark.results) == set(strategies.STRATEGY_ORDER)
    text = render_report(benchmark, commands=["x"])
    for number in range(1, 6):
        assert f"\n## {number}. " in text
    assert "only a joint repair is enough" in text
    # The two rules without a scenario-specific order cannot beat a perfectly learnable signal.
    assert mean_tests(benchmark.results[ML_OUTCOME], test.cases) < mean_tests(
        benchmark.results[FIXED_ORDER], test.cases
    )
    assert render_report(benchmark, commands=["x"]) == text
    assert f"`{ML_DIAGNOSIS}`" in text


def test_more_training_scenarios_cost_more_simulations() -> None:
    cases = learnable(80)
    curve = learning_curve(CaseSet({}, 200, tuple(cases)), cases, 1.0)
    assert [p.share for p in curve] == list(strategies.CURVE_SHARES)
    assert curve[-1].simulations == 200 + 80 * 5
    assert curve[0].simulations < curve[-1].simulations


def test_an_unseen_type_is_left_out_of_the_training() -> None:
    cases = learnable(60)
    # Without cut-ins the ranker has never seen this answer, so it cannot rank it first.
    marked = [
        replace(c, useful=(BRAKE,) if c.scenario_type == "cut_in" else (SPEED,)) for c in cases
    ]
    unseen = {u.scenario_type: u for u in unseen_types(marked, marked, 1.0)}
    assert set(unseen) == {"cut_in", "emergency_braking", "stop_and_go"}
    assert mean_tests(unseen["cut_in"].without, unseen["cut_in"].cases) > 1.0


def test_development_selection_does_not_depend_on_test_cases() -> None:
    chosen = develop(learnable(80))
    assert chosen.penalty in chosen.penalty_tests
    assert chosen.penalty_tests[chosen.penalty] == min(chosen.penalty_tests.values())


def test_interaction_names() -> None:
    assert interaction(case([BRAKE])) == "exactly one repair is enough"
    assert interaction(case([BRAKE, SPEED])) == "either repair is enough"
    assert interaction(case([], [PAIRS[0]])) == "only a joint repair is enough"
    assert interaction(case([NONE])) == "fails with every component nominal"
    assert interaction(case()) == "no supported finding"


def small_recipe() -> DatasetConfig:
    recipe = load_json(RECIPE, DatasetConfig)
    return recipe.model_copy(update={"base_scenarios_per_type": 2})


def test_fresh_jobs_run_each_scenario_with_none_one_and_both_faults() -> None:
    jobs = fresh_jobs(small_recipe())
    assert len(jobs) == 2 * 3 * 4
    for start in range(0, len(jobs), 4):
        nominal, first, second, both = (job.setup for job in jobs[start : start + 4])
        assert {s.scenario.scenario_hash() for s in (nominal, first, second, both)} == {
            nominal.scenario.scenario_hash()
        }
        assert both.faults == (*first.faults, *second.faults)
        assert first.faults[0].fault_type is not second.faults[0].fault_type


def test_replay_agrees_with_the_real_engine_and_cases_are_cached(tmp_path: Path) -> None:
    recipe = small_recipe()
    digest = model_hash(recipe)
    cases = fresh_cases(recipe, digest, tmp_path)
    assert cases.cases, "the small recipe has no failure to check"
    assert fresh_cases(recipe, digest, tmp_path, workers=99) == cases  # nothing is simulated
    jobs = {job.case_id: job for job in fresh_jobs(recipe)}
    config = InvestigationConfig(test_pairs=True, stop_at_first_support=True)
    compared = 0
    with HighwayEnvBackend() as backend:
        for item in cases.cases:
            setup = jobs[item.case_id].setup
            if NONE in item.useful:  # the engine stops at components only
                continue
            original, _ = observe_original(setup, backend)
            assert original.verdict is Verdict.FAIL
            result = investigate(
                setup.scenario,
                original,
                HiddenRunSimulator(setup, backend),
                config,
                created_at_utc=original.result.metadata.created_at_utc,  # type: ignore[union-attr]
            ).result
            expected = rule_results([item], [item])[RULE_GUIDED][item.case_id]
            assert result.simulations_used == 1 + expected.tests
            found = result.termination is InvestigationTermination.SUPPORT_FOUND
            assert found == bool(item.useful or item.useful_pairs)
            compared += 1
    assert compared, "no failure explained by a component"
    with pytest.raises(ValueError, match="repeats a scenario"):
        used = [job.setup.scenario.scenario_hash() for job in jobs.values()]
        fresh_cases(recipe, digest, tmp_path / "other", used_scenarios=used)


def test_a_run_that_passes_is_not_a_case() -> None:
    jobs = fresh_jobs(small_recipe())
    nominal = [job for job in jobs if job.case_id.endswith("-0")]
    assert None in [investigate_case(job) for job in nominal]
