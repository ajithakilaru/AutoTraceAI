"""Score stored diagnoses against hidden fault labels, after they were made.

The truth is the component on which a fault was *injected*. That is not proof that the
fault caused the failure, so failures whose nominal partner run passes are also scored on
their own. Confidence intervals resample base scenarios, because runs of one base
scenario are not independent.
"""

import json
from collections import Counter
from collections.abc import Callable, Mapping, Sequence
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Final

import numpy as np

from autotrace_ai.schemas.dataset import PartitionName
from autotrace_ai.schemas.diagnosis import DiagnosisSet, Mechanism
from autotrace_ai.schemas.safety import Verdict
from autotrace_ai.storage.layout import StoreLayout
from autotrace_ai.storage.private import GroundTruthStore
from autotrace_ai.storage.public import PublicStore
from autotrace_ai.training.diagnosis import development_mechanisms, mechanism_of

BOOTSTRAP_SAMPLES: Final = 2000
BOOTSTRAP_SEED: Final = 0
SCENARIO_BASELINE: Final = "scenario_type_only"
"""Reference that names the commonest development mechanism of the scenario type."""


@dataclass(frozen=True)
class DiagnosisCase:
    """One scored failure: the truth and the ranking of one method."""

    run_id: str
    base_scenario_id: str
    scenario_type: str
    truth: Mechanism
    fault_decisive: bool
    ranking: tuple[Mechanism, ...]


@dataclass(frozen=True)
class DiagnosisScores:
    """Scores of one method on one set of failures.

    Attributes:
        run_count: Failures scored.
        top1: Share whose first hypothesis is the injected mechanism.
        top1_interval: 95% bootstrap interval of ``top1`` over base scenarios.
        balanced_accuracy: Mean over the mechanisms present of their top-1 recall.
        top2: Share with the injected mechanism among the first two; ``None`` if the
            method names one mechanism only.
        recall: Top-1 recall per mechanism present.
        precision: Top-1 precision per mechanism; ``None`` where it was never named.
        confusion: Count of first hypotheses per true mechanism.
    """

    run_count: int
    top1: float
    top1_interval: tuple[float, float]
    balanced_accuracy: float
    top2: float | None
    recall: dict[str, float]
    precision: dict[str, float | None]
    confusion: dict[str, dict[str, int]]


def score_cases(cases: Sequence[DiagnosisCase]) -> DiagnosisScores:
    """Score a set of cases.

    Raises:
        ValueError: If there are no cases.
    """
    if not cases:
        raise ValueError("no failures to score")
    hits = np.array([case.ranking[0] is case.truth for case in cases], dtype=float)
    groups: dict[str, list[int]] = {}
    for index, case in enumerate(cases):
        groups.setdefault(case.base_scenario_id, []).append(index)
    sums = np.array([[hits[rows].sum(), len(rows)] for rows in groups.values()])
    rng = np.random.default_rng(BOOTSTRAP_SEED)
    drawn = sums[rng.integers(0, len(sums), size=(BOOTSTRAP_SAMPLES, len(sums)))].sum(axis=1)
    low, high = np.percentile(drawn[:, 0] / drawn[:, 1], [2.5, 97.5])
    confusion = {
        truth.value: {
            named.value: sum(c.truth is truth and c.ranking[0] is named for c in cases)
            for named in Mechanism
        }
        for truth in Mechanism
        if any(c.truth is truth for c in cases)
    }
    recall = {truth: row[truth] / sum(row.values()) for truth, row in confusion.items()}
    named_counts = Counter(c.ranking[0].value for c in cases)
    return DiagnosisScores(
        run_count=len(cases),
        top1=float(hits.mean()),
        top1_interval=(float(low), float(high)),
        balanced_accuracy=float(np.mean(list(recall.values()))),
        top2=(
            None
            if any(len(c.ranking) < 2 for c in cases)
            else float(np.mean([c.truth in c.ranking[:2] for c in cases]))
        ),
        recall=recall,
        precision={
            m.value: (
                confusion.get(m.value, {}).get(m.value, 0) / named_counts[m.value]
                if named_counts[m.value]
                else None
            )
            for m in Mechanism
        },
        confusion=confusion,
    )


def diagnosis_cases(
    root: Path,
    dataset: str,
    partition: PartitionName,
    rankings: Mapping[str, tuple[Mechanism, ...]],
) -> list[DiagnosisCase]:
    """Join the rankings of a partition's failed runs with the hidden labels.

    Raises:
        ValueError: If a failed run of the partition has no diagnosis.
    """
    with (
        PublicStore(root, read_only=True) as public,
        GroundTruthStore(root, read_only=True) as private,
    ):
        members = {r: base for r, base, part in public.dataset_runs(dataset) if part is partition}
        rows = {run_id: public.run_row(run_id) for run_id in members}
        truth = {r: mechanism_of(private.load_label(r).fault.fault_type) for r in members}
    failed = [r for r in members if Verdict(rows[r]["verdict"]) is Verdict.FAIL]
    missing = [r for r in failed if r not in rankings]
    if missing:
        raise ValueError(f"{len(missing)} failed runs have no diagnosis; run `diagnose` again")
    nominal_passes = {
        rows[r]["scenario_hash"]
        for r in members
        if truth[r] is Mechanism.NO_COMPONENT and Verdict(rows[r]["verdict"]) is Verdict.PASS
    }
    return [
        DiagnosisCase(
            run_id=r,
            base_scenario_id=members[r],
            scenario_type=str(rows[r]["scenario_type"]),
            truth=truth[r],
            fault_decisive=rows[r]["scenario_hash"] in nominal_passes,
            ranking=rankings[r],
        )
        for r in failed
    ]


def scenario_type_rankings(root: Path, dataset: str) -> dict[str, tuple[Mechanism, ...]]:
    """Name for every failed run the commonest development mechanism of its scenario type.

    Shows how much the scenario type alone gives away. Reads development labels only.

    Raises:
        ValueError: If a scenario type has failures but none in development.
    """
    with PublicStore(root, read_only=True) as public:
        runs = [(r, part, public.run_row(r)) for r, _, part in public.dataset_runs(dataset)]
    failed = [(r, p, str(row["scenario_type"])) for r, p, row in runs if row["verdict"] == "fail"]
    development = {r: kind for r, p, kind in failed if p is PartitionName.DEVELOPMENT}
    counts: dict[str, Counter[Mechanism]] = {}
    for run_id, truth in development_mechanisms(root, dataset, list(development)).items():
        counts.setdefault(development[run_id], Counter())[truth] += 1
    unseen = {kind for _, _, kind in failed} - set(counts)
    if unseen:
        raise ValueError(f"no development failure of scenario types {sorted(unseen)}")
    order = list(Mechanism)
    # max() keeps the first of equals, so ties follow the order of the mechanisms.
    best = {kind: max(order, key=counter.__getitem__) for kind, counter in counts.items()}
    return {r: (best[kind],) for r, _, kind in failed}


SCOPES: Final[dict[str, Callable[[DiagnosisCase], bool]]] = {
    "all failures": lambda case: True,
    "fault made the difference": lambda case: case.fault_decisive,
}
"""Named subsets of the failures. The second: the same scenario passes without the fault."""

ScoresByScope = dict[str, DiagnosisScores]


def score_method(
    root: Path,
    dataset: str,
    partition: PartitionName,
    rankings: Mapping[str, tuple[Mechanism, ...]],
) -> ScoresByScope:
    """Score one method on every scope and scenario type of a partition."""
    cases = diagnosis_cases(root, dataset, partition, rankings)
    if not cases:
        raise ValueError(f"the {partition.value} partition of {dataset} has no failed run")
    selected = {name: [c for c in cases if keep(c)] for name, keep in SCOPES.items()}
    for kind in sorted({case.scenario_type for case in cases}):
        selected[f"scenario type {kind}"] = [c for c in cases if c.scenario_type == kind]
    return {name: score_cases(chosen) for name, chosen in selected.items() if chosen}


def rankings_of(diagnoses: DiagnosisSet) -> dict[str, tuple[Mechanism, ...]]:
    """Return the ranked mechanisms per run of a stored set of diagnoses."""
    return {d.run_id: tuple(h.mechanism for h in d.hypotheses) for d in diagnoses.diagnoses}


def write_scores(root: Path, dataset: str, results: dict[str, dict[str, ScoresByScope]]) -> Path:
    """Write the scores to the ground-truth half: they derive from fault labels."""
    path = StoreLayout(root).private_dir / "diagnosis" / dataset / "scores.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    data = {
        part: {
            method: {scope: asdict(scores) for scope, scores in scopes.items()}
            for method, scopes in methods.items()
        }
        for part, methods in results.items()
    }
    temporary = path.with_name(path.name + ".tmp")
    temporary.write_text(json.dumps(data, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    temporary.replace(path)
    return path


def _share(value: float | None) -> str:
    return "n/a" if value is None else f"{value:.1%}"


def render_diagnosis_report(
    results: dict[str, dict[str, ScoresByScope]],
    *,
    dataset: str,
    commands: Sequence[str],
    source_hashes: Mapping[str, str],
    dataset_seed: int,
    dataset_config_hash: str,
) -> str:
    """Render the Markdown report: partition, then method, then scope."""
    lines = [
        "# Diagnosis benchmark",
        "",
        "Which component malfunctioned in a failed run, ranked from public telemetry "
        "features. The supervised model learned from the fault labels of development "
        "failures only. Validation and evaluation labels were read only to score the stored "
        "diagnoses.",
        "",
        "Every diagnosis is a **hypothesis**. Naming the component that carried a fault "
        "does not show that the fault caused the failure; that needs a counterfactual run.",
        "",
        f"- Dataset: `{dataset}`, seed {dataset_seed}, configuration hash `{dataset_config_hash}`",
        *(f"- Command: `{command}`" for command in commands),
        *(f"- Source hash, {name}: `{value}`" for name, value in source_hashes.items()),
        f"- Intervals: 95%, {BOOTSTRAP_SAMPLES} bootstrap samples of base scenarios, "
        f"seed {BOOTSTRAP_SEED}",
        "",
        "Methods:",
        "",
        "- `supervised`: logistic regression on the restricted features.",
        "- `label_free`: compares linked features with passing development runs; no labels.",
        f"- `{SCENARIO_BASELINE}`: always names the commonest development mechanism of the "
        "scenario type. It shows what the scenario type alone gives away.",
    ]
    for partition, methods in results.items():
        lines += [
            "",
            f"## {partition.capitalize()} partition",
            "",
            "| Method | Failures | Runs | First correct | 95% interval | "
            "Balanced accuracy | In first two |",
            "|---|---|---:|---:|---:|---:|---:|",
        ]
        for method, scopes in methods.items():
            for scope, s in scopes.items():
                low, high = s.top1_interval
                lines.append(
                    f"| {method} | {scope} | {s.run_count} | {_share(s.top1)} | "
                    f"{_share(low)} to {_share(high)} | {_share(s.balanced_accuracy)} | "
                    f"{_share(s.top2)} |"
                )
        for method, scopes in methods.items():
            if method == SCENARIO_BASELINE:
                continue
            s = scopes["all failures"]
            names = [m.value for m in Mechanism]
            lines += [
                "",
                f"First hypothesis of `{method}` per true mechanism, all failures:",
                "",
                "| Injected on | " + " | ".join(names) + " | Recall | Precision |",
                "|---|" + "---:|" * (len(names) + 2),
            ]
            lines += [
                f"| {truth} | "
                + " | ".join(str(row[name]) for name in names)
                + f" | {_share(s.recall[truth])} | {_share(s.precision[truth])} |"
                for truth, row in s.confusion.items()
            ]
    lines += [
        "",
        "## Reading the results",
        "",
        "- Balanced accuracy is the mean recall over the mechanisms present; naming one of "
        "four mechanisms every time gives 25%.",
        "- *Fault made the difference* holds faulty runs whose scenario passes without the "
        "fault. There the injected component is the relevant one.",
        "- Runs of the same scenario share a group, which would give information away. No "
        "method uses it: each run is diagnosed on its own.",
        "- Training and scoring use the same simulator, fault generators and clean signals, "
        "so expect lower numbers elsewhere. The features were designed by someone who knew the "
        "fault families.",
        "- In some cut-in runs the sensor never detects the vehicle that collides with the ego "
        "(see `docs/limitations.md`). Those failures cannot be told apart from public data.",
        "",
    ]
    return "\n".join(lines)
