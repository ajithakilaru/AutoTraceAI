"""Does a learned order of counterfactual tests need fewer simulations than rules?

Every strategy is evaluated on the same exhaustive evidence (``strategy_cases``). It orders
the four single tests; the engine's rule about pairs applies to all: pairs are tested only
when no single test explained the failure, here ordered by their weaker member.

The cost of a failure is the number of tests up to and including the first supported
finding, or all tests if there is none. Every strategy sees the same runs and the same
rule, so what a run shows never depends on the strategy. Quality can differ only when the
budget is short, so it is reported per budget.
"""

from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from functools import cache
from itertools import combinations, permutations
from typing import Final

import numpy as np

from autotrace_ai.benchmarks.strategy_cases import CaseSet, StrategyCase, feature_table
from autotrace_ai.diagnosis.ranking import model_scores
from autotrace_ai.schemas.dataset import PartitionName
from autotrace_ai.schemas.diagnosis import DiagnosisModel, Mechanism
from autotrace_ai.training.interventions import (
    PENALTIES,
    Scores,
    fit_ranker,
    out_of_fold_scores,
)

BOOTSTRAP_SAMPLES: Final = 2000
BOOTSTRAP_SEED: Final = 0
CURVE_SHARES: Final = (0.05, 0.1, 0.25, 0.5, 1.0)
CURVE_REPEATS: Final = 10
CURVE_SEED: Final = 0

RANDOM: Final = "random"
RULE_GUIDED: Final = "rule_guided"
RULE_SUSPICION: Final = "rule_suspicion"
FIXED_ORDER: Final = "fixed_order"
TYPE_ORDER: Final = "order_per_type"
ML_DIAGNOSIS: Final = "ml_diagnosis"
ML_OUTCOME: Final = "ml_outcome"
BEST_POSSIBLE: Final = "best_possible"
RULES: Final = (RULE_GUIDED, RULE_SUSPICION, FIXED_ORDER, TYPE_ORDER)
"""Strategies without machine learning. The best one on development data is the reference."""

_SINGLES: Final = tuple(Mechanism)
_COMPONENTS: Final = tuple(m for m in Mechanism if m is not Mechanism.NO_COMPONENT)
_PAIRS: Final = tuple(combinations(sorted(_COMPONENTS), 2))
MAX_TESTS: Final = len(_SINGLES) + len(_PAIRS)


@dataclass(frozen=True)
class Result:
    """What one strategy achieved on one failure. Random order gives expected values.

    Attributes:
        tests: Tests until the first supported finding, or all tests if there is none.
        explained_within: Chance of a supported finding within 1, 2, ... tests.
        all_within: Chance that every supported finding was made within 1, 2, ... tests;
            0 if the failure has none.
    """

    tests: float
    explained_within: tuple[float, ...]
    all_within: tuple[float, ...]


def replay(
    case: StrategyCase, order: Sequence[Mechanism], pair_order: Sequence[tuple[Mechanism, ...]]
) -> Result:
    """Return what testing in this order gives."""
    if case.useful:
        positions = [order.index(m) + 1 for m in case.useful]
    else:
        positions = [len(order) + pair_order.index(p) + 1 for p in case.useful_pairs]
    first = min(positions, default=MAX_TESTS)
    last = max(positions, default=MAX_TESTS)
    budgets = range(1, MAX_TESTS + 1)
    return Result(
        tests=first,
        explained_within=tuple(float(bool(positions) and first <= b) for b in budgets),
        all_within=tuple(float(bool(positions) and last <= b) for b in budgets),
    )


def ranked(case: StrategyCase, scores: Mapping[Mechanism, float]) -> Result:
    """Test by falling score. Ties keep the order of the mechanisms."""
    order = sorted(_SINGLES, key=lambda m: -scores[m])
    pairs = sorted(_PAIRS, key=lambda pair: -min(scores[m] for m in pair))
    return replay(case, order, pairs)


def _mean(results: Sequence[Result]) -> Result:
    return Result(
        tests=float(np.mean([r.tests for r in results])),
        explained_within=tuple(np.mean([r.explained_within for r in results], axis=0).tolist()),
        all_within=tuple(np.mean([r.all_within for r in results], axis=0).tolist()),
    )


@cache
def _random_result(
    useful: tuple[Mechanism, ...], pairs: tuple[tuple[Mechanism, ...], ...]
) -> Result:
    case = StrategyCase("", "", "", 0, {}, {}, useful, pairs, 0)  # type: ignore[arg-type]
    if useful:
        return _mean([replay(case, order, _PAIRS) for order in permutations(_SINGLES)])
    return _mean([replay(case, _SINGLES, order) for order in permutations(_PAIRS)])


def random_order(case: StrategyCase) -> Result:
    """Return the exact expectation over all equally likely orders."""
    return _random_result(case.useful, case.useful_pairs)


def rule_guided_scores(case: StrategyCase) -> dict[Mechanism, float]:
    """The engine's default: components by suspicion, the scenario itself last."""
    return {**case.suspicion, Mechanism.NO_COMPONENT: -1.0}


def usefulness_shares(cases: Sequence[StrategyCase]) -> dict[Mechanism, float]:
    """Return how often each test was useful."""
    return {m: float(np.mean([m in case.useful for case in cases])) for m in _SINGLES}


def best_possible(case: StrategyCase) -> Result:
    """Return the result of knowing the answer in advance."""
    paired = {m for pair in case.useful_pairs for m in pair}
    order = sorted(_SINGLES, key=lambda m: m not in case.useful)
    pairs = sorted(_PAIRS, key=lambda p: p not in case.useful_pairs)
    assert not (case.useful and paired)
    return replay(case, order, pairs)


Results = dict[str, dict[str, Result]]
"""Result per strategy and failure."""


def rule_results(cases: Sequence[StrategyCase], training: Sequence[StrategyCase]) -> Results:
    """Evaluate every strategy that needs no model. Two of them count training outcomes."""
    shares = usefulness_shares(training)
    by_type = {
        kind: usefulness_shares([c for c in training if c.scenario_type == kind])
        for kind in {c.scenario_type for c in training}
    }
    return {
        RANDOM: {c.case_id: random_order(c) for c in cases},
        RULE_GUIDED: {c.case_id: ranked(c, rule_guided_scores(c)) for c in cases},
        RULE_SUSPICION: {c.case_id: ranked(c, c.suspicion) for c in cases},
        FIXED_ORDER: {c.case_id: ranked(c, shares) for c in cases},
        TYPE_ORDER: {c.case_id: ranked(c, by_type.get(c.scenario_type, shares)) for c in cases},
        BEST_POSSIBLE: {c.case_id: best_possible(c) for c in cases},
    }


def score_results(cases: Sequence[StrategyCase], scores: Scores) -> dict[str, Result]:
    """Evaluate a strategy given by its scores."""
    return {c.case_id: ranked(c, scores[c.case_id]) for c in cases}


def mean_tests(results: Mapping[str, Result], cases: Sequence[StrategyCase]) -> float:
    """Return the mean number of tests."""
    return float(np.mean([results[c.case_id].tests for c in cases]))


def interval(cases: Sequence[StrategyCase], values: Sequence[float]) -> tuple[float, float]:
    """Return the 95% bootstrap interval of a mean, resampling base scenarios."""
    groups: dict[str, list[float]] = {}
    for case, value in zip(cases, values, strict=True):
        groups.setdefault(case.base_scenario_id, []).append(value)
    sums = np.array([[sum(group), len(group)] for group in groups.values()])
    rng = np.random.default_rng(BOOTSTRAP_SEED)
    drawn = sums[rng.integers(0, len(sums), size=(BOOTSTRAP_SAMPLES, len(sums)))].sum(axis=1)
    low, high = np.percentile(drawn[:, 0] / drawn[:, 1], [2.5, 97.5])
    return float(low), float(high)


@dataclass(frozen=True)
class Development:
    """Everything decided on development failures, before any test case is looked at.

    Attributes:
        penalty: Selected penalty of the learned strategy.
        penalty_tests: Cross-validated mean tests per candidate penalty.
        results: Results on development failures; the learned strategy out of fold.
        reference: The rule with the fewest mean tests.
    """

    penalty: float
    penalty_tests: dict[float, float]
    results: Results
    reference: str


def _useful(cases: Sequence[StrategyCase]) -> dict[str, tuple[Mechanism, ...]]:
    return {case.case_id: case.useful for case in cases}


def develop(cases: Sequence[StrategyCase]) -> Development:
    """Select the penalty and the reference rule by means of development failures only.

    The two counted orders are judged on the failures they were counted on; a few counts
    from hundreds of failures leave little to overfit.
    """
    table = feature_table(cases, PartitionName.DEVELOPMENT)
    learned = {
        c: score_results(cases, out_of_fold_scores(table, _useful(cases), c)) for c in PENALTIES
    }
    tests = {c: mean_tests(result, cases) for c, result in learned.items()}
    penalty = min(PENALTIES, key=lambda c: (tests[c], c))  # ties: the stronger penalty
    results = {**rule_results(cases, cases), ML_OUTCOME: learned[penalty]}
    reference = min(RULES, key=lambda name: mean_tests(results[name], cases))
    return Development(penalty, tests, results, reference)


def learned_results(
    training: Sequence[StrategyCase], cases: Sequence[StrategyCase], penalty: float
) -> dict[str, Result]:
    """Train on one set of failures and evaluate on another."""
    ranker = fit_ranker(
        feature_table(training, PartitionName.DEVELOPMENT), _useful(training), penalty
    )
    return score_results(cases, ranker.scores(feature_table(cases, PartitionName.EVALUATION)))


@dataclass(frozen=True)
class CurvePoint:
    """Result of training on part of the development scenarios, over repeated draws.

    Attributes:
        share: Share of the development base scenarios that had failures.
        failures: Mean number of training failures.
        simulations: Mean offline simulations: the runs that were searched for failures,
            in proportion, and the investigations.
        tests: Mean tests on the test failures.
        lowest: Lowest mean of any draw.
        highest: Highest mean of any draw.
    """

    share: float
    failures: float
    simulations: float
    tests: float
    lowest: float
    highest: float


def learning_curve(
    development: CaseSet, cases: Sequence[StrategyCase], penalty: float
) -> list[CurvePoint]:
    """Train on growing shares of the development base scenarios."""
    bases = sorted({case.base_scenario_id for case in development.cases})
    rng = np.random.default_rng(CURVE_SEED)
    points = []
    for share in CURVE_SHARES:
        size = max(2, round(share * len(bases)))
        draws = []
        for _ in range(CURVE_REPEATS if size < len(bases) else 1):
            chosen = set(rng.permutation(bases)[:size].tolist())
            subset = [c for c in development.cases if c.base_scenario_id in chosen]
            simulations = development.original_runs * size / len(bases)
            simulations += sum(c.simulations for c in subset)
            tests = mean_tests(learned_results(subset, cases, penalty), cases)
            draws.append((len(subset), simulations, tests))
        failures, simulated, means = zip(*draws, strict=True)
        points.append(
            CurvePoint(
                share,
                float(np.mean(failures)),
                float(np.mean(simulated)),
                float(np.mean(means)),
                min(means),
                max(means),
            )
        )
    return points


@dataclass(frozen=True)
class UnseenType:
    """Results on one scenario type by strategies trained without it and with it."""

    scenario_type: str
    cases: tuple[StrategyCase, ...]
    without: dict[str, Result]
    fixed_without: dict[str, Result]


def unseen_types(
    training: Sequence[StrategyCase], cases: Sequence[StrategyCase], penalty: float
) -> list[UnseenType]:
    """Leave each scenario type out of the training and test on it.

    The penalty was selected on all types, which slightly favours the learned strategy.
    """
    found = []
    for kind in sorted({case.scenario_type for case in cases}):
        others = [c for c in training if c.scenario_type != kind]
        chosen = tuple(c for c in cases if c.scenario_type == kind)
        shares = usefulness_shares(others)
        found.append(
            UnseenType(
                kind,
                chosen,
                learned_results(others, chosen, penalty),
                {c.case_id: ranked(c, shares) for c in chosen},
            )
        )
    return found


def diagnosis_model_results(
    cases: Sequence[StrategyCase], model: DiagnosisModel
) -> dict[str, Result]:
    """Order the tests by the diagnosis model that was trained on fault labels."""
    table = feature_table(cases, PartitionName.EVALUATION)
    scores = model_scores(table, model)
    return score_results(
        cases,
        {
            str(case_id): dict(zip(model.mechanisms, map(float, row), strict=True))
            for case_id, row in zip(table.index, scores, strict=True)
        },
    )


def interaction(case: StrategyCase) -> str:
    """Name how the components of a failure interact, from the counterfactual runs."""
    components = [m for m in case.useful if m is not Mechanism.NO_COMPONENT]
    if Mechanism.NO_COMPONENT in case.useful:
        return "fails with every component nominal"
    if len(components) > 1:
        return "either repair is enough"
    if components:
        return "exactly one repair is enough"
    return "only a joint repair is enough" if case.useful_pairs else "no supported finding"


SCOPES: Final[dict[str, Callable[[StrategyCase], bool]]] = {
    "all failures": lambda c: True,
    "no fault": lambda c: c.fault_count == 0,
    "one fault": lambda c: c.fault_count == 1,
    "two faults at once": lambda c: c.fault_count == 2,
    "a component repair explains it": lambda c: (
        bool(c.useful or c.useful_pairs) and Mechanism.NO_COMPONENT not in c.useful
    ),
}


@dataclass(frozen=True)
class Benchmark:
    """All results that the report shows."""

    development_cases: CaseSet
    development: Development
    test_cases: CaseSet
    results: Results
    curve: list[CurvePoint]
    unseen: list[UnseenType]


def run_benchmark(development_set: CaseSet, test_set: CaseSet, model: DiagnosisModel) -> Benchmark:
    """Decide everything on development failures, then evaluate once on the test failures."""
    training, cases = development_set.cases, test_set.cases
    development = develop(training)
    return Benchmark(
        development_set,
        development,
        test_set,
        {
            **rule_results(cases, training),
            ML_DIAGNOSIS: diagnosis_model_results(cases, model),
            ML_OUTCOME: learned_results(training, cases, development.penalty),
        },
        learning_curve(development_set, cases, development.penalty),
        unseen_types(training, cases, development.penalty),
    )


STRATEGY_ORDER: Final = (
    RANDOM,
    RULE_GUIDED,
    RULE_SUSPICION,
    FIXED_ORDER,
    TYPE_ORDER,
    ML_DIAGNOSIS,
    ML_OUTCOME,
    BEST_POSSIBLE,
)


def difference(
    cases: Sequence[StrategyCase], a: Mapping[str, Result], b: Mapping[str, Result]
) -> tuple[float, tuple[float, float]]:
    """Return the mean of ``a - b`` in tests per failure, with its paired interval."""
    values = [a[c.case_id].tests - b[c.case_id].tests for c in cases]
    return float(np.mean(values)), interval(cases, values)


def difference_text(
    cases: Sequence[StrategyCase], a: Mapping[str, Result], b: Mapping[str, Result]
) -> str:
    """Return the difference as text, for example ``-0.30 (-0.42 to -0.18)``."""
    mean, (low, high) = difference(cases, a, b)
    return f"{mean:+.2f} ({low:+.2f} to {high:+.2f})"


def _within(results: Mapping[str, Result], cases: Sequence[StrategyCase], budget: int) -> str:
    return f"{np.mean([results[c.case_id].explained_within[budget - 1] for c in cases]):.1%}"


def _all_within(results: Mapping[str, Result], cases: Sequence[StrategyCase], budget: int) -> str:
    return f"{np.mean([results[c.case_id].all_within[budget - 1] for c in cases]):.1%}"


def _strategy_table(results: Results, cases: Sequence[StrategyCase]) -> list[str]:
    lines = [
        "| Strategy | Mean tests | 95% interval | Explained by test 1 | by test 2 | "
        "by test 3 | Every supported finding by test 2 |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ]
    for name in STRATEGY_ORDER:
        if name in results:
            own = results[name]
            low, high = interval(cases, [own[c.case_id].tests for c in cases])
            shares = " | ".join(_within(own, cases, b) for b in (1, 2, 3))
            lines.append(
                f"| `{name}` | {mean_tests(own, cases):.2f} | {low:.2f} to {high:.2f} | "
                f"{shares} | {_all_within(own, cases, 2)} |"
            )
    return lines


def _verdict(low: float, high: float) -> str:
    if high < 0:
        return "fewer tests"
    return "more tests" if low > 0 else "no clear difference"


def _means_row(label: str, cases: Sequence[StrategyCase], results: Results, against: str) -> str:
    means = " | ".join(f"{mean_tests(results[n], cases):.2f}" for n in STRATEGY_ORDER)
    changes = " | ".join(
        difference_text(cases, results[ML_OUTCOME], results[rule])
        for rule in (against, RULE_SUSPICION)
    )
    return f"| {label} | {len(cases)} | {means} | {changes} |"


def render_report(benchmark: Benchmark, *, commands: Sequence[str]) -> str:
    """Render the Markdown report."""
    development, results = benchmark.development, benchmark.results
    training, cases = benchmark.development_cases.cases, benchmark.test_cases.cases
    reference = development.reference
    header = "| Subset | Failures | " + " | ".join(f"`{n}`" for n in STRATEGY_ORDER)
    header += f" | `{ML_OUTCOME}` minus `{reference}` | `{ML_OUTCOME}` minus `{RULE_SUSPICION}` |"
    ruler = "|---|" + "---:|" * (len(STRATEGY_ORDER) + 3)
    several = sum(len(c.useful) > 1 or len(c.useful_pairs) > 1 for c in cases)
    unexplained = sum(not c.useful and not c.useful_pairs for c in cases)
    offline = benchmark.development_cases.original_runs
    investigations = benchmark.development_cases.investigation_runs

    lines = [
        "# Strategy benchmark: which counterfactual test first?",
        "",
        "Does machine learning find a supported explanation of a failure with fewer simulations "
        "than engineering rules? Generated file; every number comes from simulations of this "
        "repository.",
        "",
        *(f"- Command: `{command}`" for command in commands),
        f"- Training failures: {len(training)} development failures, "
        f"source `{benchmark.development_cases.key['source']}`",
        f"- Test failures: {len(cases)} of {benchmark.test_cases.original_runs} fresh runs, "
        f"source `{benchmark.test_cases.key['source']}`",
        f"- Package version {benchmark.test_cases.key['package_version']}, feature "
        f"specification `{benchmark.test_cases.key['feature_spec_hash']}`",
        f"- Intervals: 95%, {BOOTSTRAP_SAMPLES} bootstrap samples of base scenarios, "
        f"seed {BOOTSTRAP_SEED}; differences are paired",
        "",
        "## Method",
        "",
        "Each failure was investigated once with every test: three component repairs, a run "
        "with every component nominal and, if none of these explained it, three paired "
        "repairs. A strategy only sets the order, so all are compared on the same "
        "deterministic runs. *Mean tests* counts simulations up to the first supported "
        f"finding, or all {MAX_TESTS} if there is none. The reproduction run, one per failure "
        "for every strategy, is not counted.",
        "",
        "| Strategy | Order of the tests | Learned from |",
        "|---|---|---|",
        f"| `{RANDOM}` | exact average over all orders | nothing |",
        f"| `{RULE_GUIDED}` | the engine's default: components by telemetry thresholds, the "
        "scenario last | nothing |",
        f"| `{RULE_SUSPICION}` | the same thresholds, but the scenario competes with one minus "
        "the highest suspicion | nothing |",
        f"| `{FIXED_ORDER}` | always the same, most often useful first | training outcomes |",
        f"| `{TYPE_ORDER}` | a fixed order for each scenario type | training outcomes |",
        f"| `{ML_DIAGNOSIS}` | the diagnosis classifier's ranking | fault labels of development "
        "failures |",
        f"| `{ML_OUTCOME}` | logistic regression per test on telemetry features | training "
        "outcomes, no fault labels |",
        f"| `{BEST_POSSIBLE}` | knows the answer; a bound, not a strategy | - |",
        "",
        "The penalty of the learned strategy and the reference rule were chosen on development "
        f"failures only. The reference is the best rule there: **`{reference}`**.",
        "",
        "## Development failures",
        "",
        f"`{ML_OUTCOME}` is judged by grouped cross-validation. Penalties: "
        + ", ".join(
            f"C={c:g} {value:.3f}" + (" (selected)" if c == development.penalty else "")
            for c, value in development.penalty_tests.items()
        )
        + " mean tests.",
        "",
        *_strategy_table(development.results, training),
        "",
        "## 1. Does ML select useful tests earlier?",
        "",
        "Fresh test failures.",
        "",
        *_strategy_table(results, cases),
        "",
        f"{several} of {len(cases)} test failures have more than one supported finding; stopping "
        f"at the first leaves the others untested. {unexplained} have none, so every strategy "
        "runs all tests on them.",
        "",
        "Quality: a finding follows from the runs, not from the strategy, so with enough budget "
        "all strategies end with the same findings. They differ only under a short budget, "
        "which the last four columns show.",
        "",
        "## 2. Does it work on unseen scenarios?",
        "",
        "No test scenario occurs in the training data, but the table above uses the same three "
        "scenario types. Here each type is left out of the training and then tested:",
        "",
        f"| Unseen type | Failures | `{ML_OUTCOME}` trained without it | `{ML_OUTCOME}` trained "
        f"with it | `{FIXED_ORDER}` without it | `{RULE_GUIDED}` | `{RULE_SUSPICION}` | "
        f"Without it minus `{RULE_SUSPICION}` |",
        "|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for item in benchmark.unseen:
        means = (
            item.without,
            results[ML_OUTCOME],
            item.fixed_without,
            results[RULE_GUIDED],
            results[RULE_SUSPICION],
        )
        lines.append(
            f"| {item.scenario_type} | {len(item.cases)} | "
            + " | ".join(f"{mean_tests(r, item.cases):.2f}" for r in means)
            + f" | {difference_text(item.cases, item.without, results[RULE_SUSPICION])} |"
        )
    lines += [
        "",
        "## 3. Is it better than engineering rules?",
        "",
        "Difference in tests per failure on the test failures; negative means fewer tests.",
        "",
        f"| Compared with | `{ML_OUTCOME}` | Reading | `{ML_DIAGNOSIS}` | Reading |",
        "|---|---:|---|---:|---|",
    ]
    for rule in RULES:
        cells = []
        for learned in (ML_OUTCOME, ML_DIAGNOSIS):
            bounds = difference(cases, results[learned], results[rule])[1]
            text = difference_text(cases, results[learned], results[rule])
            cells.append(f"{text} | {_verdict(*bounds)}")
        mark = " (reference)" if rule == reference else ""
        lines.append(f"| `{rule}`{mark} | " + " | ".join(cells) + " |")
    lines += [
        "",
        "## 4. How much offline training effort?",
        "",
        f"The training set took {offline + investigations:,} simulations: {offline:,} to find "
        f"{len(training)} failures and {investigations:,} to investigate them. "
        f"`{ML_DIAGNOSIS}` needs only the first part, and the fault labels.",
        "",
        f"The rules `{FIXED_ORDER}` and `{TYPE_ORDER}` count the same training outcomes, so the "
        f"effort is compared with `{RULE_SUSPICION}`, which needs no training. The effort is "
        "repaid once the tests saved add up to the offline simulations.",
        "",
        f"| Strategy | Offline simulations | Tests saved per failure against `{RULE_SUSPICION}` | "
        "Failures until the effort is repaid |",
        "|---|---:|---:|---:|",
    ]
    free = results[RULE_SUSPICION]
    for learned, effort in ((ML_OUTCOME, offline + investigations), (ML_DIAGNOSIS, offline)):
        change, (_, high) = difference(cases, results[learned], free)
        repaid = f"{effort / -change:,.0f}" if high < 0 else "not shown to be repaid"
        lines.append(f"| `{learned}` | {effort:,} | {0.0 - change:.2f} | {repaid} |")
    free_tests = mean_tests(free, cases)
    lines += [
        "",
        f"`{ML_OUTCOME}` trained on part of the development base scenarios "
        f"({CURVE_REPEATS} random draws, seed {CURVE_SEED}). The last column uses the mean of "
        "the draws and has no interval:",
        "",
        "| Share | Training failures | Offline simulations | Mean tests | Lowest to highest draw | "
        "Failures until repaid |",
        "|---:|---:|---:|---:|---:|---:|",
        *(
            f"| {p.share:.0%} | {p.failures:.0f} | {p.simulations:,.0f} | {p.tests:.2f} | "
            f"{p.lowest:.2f} to {p.highest:.2f} | "
            + (
                f"{p.simulations / (free_tests - p.tests):,.0f}"
                if p.tests < free_tests
                else "never"
            )
            + " |"
            for p in benchmark.curve
        ),
        "",
        "## 5. What happens when several faults interact?",
        "",
        "Mean tests per subset. Training runs carried at most one fault.",
        "",
        header,
        ruler,
        *(
            _means_row(name, chosen, results, reference)
            for name, keep in SCOPES.items()
            if (chosen := [c for c in cases if keep(c)])
        ),
        "",
        "Failures with two faults, by how the repairs interacted:",
        "",
        header,
        ruler,
    ]
    double = [c for c in cases if c.fault_count == 2]
    for name in sorted({interaction(c) for c in double}):
        lines.append(
            _means_row(name, [c for c in double if interaction(c) == name], results, reference)
        )
    lines += [
        "",
        "## Limits",
        "",
        "- Training and test use the same simulator, controller, fault generators and clean "
        "signals. The features and thresholds were designed by someone who knew the fault "
        "families.",
        "- Only four single tests exist, so no order can save more than three tests on a failure "
        "that a single test explains. The gap would differ with more components.",
        "- *Useful* includes the finding that the scenario fails with every component nominal. "
        "The subset *a component repair explains it* leaves those failures out.",
        "- A supported finding is a contributing factor in simulation, not proof of a sole cause.",
        "",
    ]
    return "\n".join(lines)
