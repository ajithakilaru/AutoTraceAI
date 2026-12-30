"""Failure diagnosis: training on development labels only, blind ranking, later scoring.

The sample store has too few development failures to train on. Training is therefore
tested on a synthetic population with the real feature columns, and the commands on a copy
of the sample store with edited verdicts. The scores mean nothing at this size.
"""

import json
import shutil
from collections.abc import Callable
from dataclasses import dataclass, field, replace
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest
from pydantic import ValidationError
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from autotrace_ai import cli
from autotrace_ai.benchmarks.diagnosis import (
    DiagnosisCase,
    diagnosis_cases,
    rankings_of,
    scenario_type_rankings,
    score_cases,
)
from autotrace_ai.diagnosis import ranking
from autotrace_ai.diagnosis.ranking import (
    LINKED_FEATURES,
    diagnose_label_free,
    diagnose_supervised,
    diagnoses_path,
    model_path,
    model_scores,
    write_json,
)
from autotrace_ai.ground_truth.faults import FaultType
from autotrace_ai.ml.pipeline import feature_columns, restricted_feature_table
from autotrace_ai.schemas.dataset import FindingStatus, PartitionName
from autotrace_ai.schemas.diagnosis import (
    Diagnosis,
    DiagnosisMethod,
    DiagnosisSet,
    Mechanism,
    RankedHypothesis,
)
from autotrace_ai.schemas.io import load_json
from autotrace_ai.storage.private import GroundTruthStore
from autotrace_ai.storage.public import PublicStore
from autotrace_ai.training import diagnosis as training
from autotrace_ai.training.diagnosis import (
    LabelAccessError,
    TrainingResult,
    development_mechanisms,
    mechanism_of,
    train_diagnosis_model,
)
from tests.conftest import REPO_ROOT

SAMPLE = REPO_ROOT / "datasets" / "sample"
DATASET = "sample_v1"
ROOT = Path("unused")


@dataclass
class Population:
    """A synthetic dataset behind fake stores that record every label read."""

    table: pd.DataFrame
    faults: dict[str, FaultType]
    verdicts: dict[str, str]
    labels_read: list[str] = field(default_factory=list)

    def public_store(self, root: Path, *, read_only: bool) -> "_Store":
        return _Store(self)


class _Store:
    def __init__(self, population: Population) -> None:
        self.population = population

    def __enter__(self) -> "_Store":
        return self

    def __exit__(self, *_: object) -> None:
        return None

    def dataset_runs(self, dataset: str) -> list[tuple[str, str, PartitionName]]:
        table = self.population.table
        return [
            (str(run_id), str(base), PartitionName(part))
            for run_id, base, part in zip(
                table.index, table["base_scenario_id"], table["partition"], strict=True
            )
        ]

    def run_row(self, run_id: str) -> dict[str, str]:
        return {"verdict": self.population.verdicts[run_id]}

    def load_label(self, run_id: str) -> SimpleNamespace:
        self.population.labels_read.append(run_id)
        return SimpleNamespace(fault=SimpleNamespace(fault_type=self.population.faults[run_id]))


@pytest.fixture
def population(monkeypatch: pytest.MonkeyPatch) -> Population:
    sample, _ = restricted_feature_table(SAMPLE, DATASET, write=False)
    columns = feature_columns(sample)
    rng = np.random.default_rng(0)
    parts = ["development"] * 30 + ["validation"] * 5 + ["evaluation"] * 5
    kinds = list(FaultType)
    rows = {}
    faults = {}
    verdicts = {}
    for base, part in enumerate(parts):
        for number, fault in enumerate(kinds):
            run_id = f"run_{base:02}_{number}"
            values = rng.normal(size=len(columns))
            values[number] += 3.0
            if rng.random() < 0.2:
                values[-1] = np.nan
            rows[run_id] = {
                **dict(zip(columns, values, strict=True)),
                "base_scenario_id": f"base_{base:02}",
                "partition": part,
                "scenario_type": "cut_in",
            }
            faults[run_id] = fault
            verdicts[run_id] = "pass" if base % 6 == 0 else "fail"
    table = pd.DataFrame.from_dict(rows, orient="index")
    result = Population(table[[c for c in sample.columns if c in table]], faults, verdicts)
    monkeypatch.setattr(ranking, "PublicStore", result.public_store)
    monkeypatch.setattr(training, "PublicStore", result.public_store)
    monkeypatch.setattr(training, "GroundTruthStore", result.public_store)
    return result


def _train(population: Population) -> TrainingResult:
    return train_diagnosis_model(ROOT, DATASET, population.table, "spec")


def _development(population: Population) -> "pd.Series[bool]":
    return population.table["partition"] == "development"


def test_every_fault_type_maps_to_its_own_mechanism() -> None:
    assert {mechanism_of(fault) for fault in FaultType} == set(Mechanism)
    assert mechanism_of(FaultType.NOMINAL) is Mechanism.NO_COMPONENT


def test_training_reads_only_labels_of_failed_development_runs(population: Population) -> None:
    result = _train(population)
    expected = [
        run_id
        for run_id in population.table.index[_development(population)]
        if population.verdicts[str(run_id)] == "fail"
    ]
    assert sorted(population.labels_read) == sorted(expected)
    assert result.model.training_run_count == len(expected) == sum(result.class_counts.values())


def test_other_partitions_do_not_change_the_model(population: Population) -> None:
    before = _train(population)
    outside = ~_development(population)
    population.table.loc[outside, feature_columns(population.table)] = 1e6
    for run_id in population.table.index[outside]:
        population.faults[str(run_id)] = FaultType.NOMINAL
        population.verdicts[str(run_id)] = "pass"
    after = _train(population)
    assert after.model == before.model
    assert after.balanced_accuracy == before.balanced_accuracy


@pytest.mark.parametrize("part", ["validation", "evaluation"])
def test_labels_outside_development_are_refused_before_any_read(
    population: Population, part: str
) -> None:
    inside = str(population.table.index[_development(population)][0])
    outside = str(population.table.index[population.table["partition"] == part][0])
    with pytest.raises(LabelAccessError):
        development_mechanisms(ROOT, DATASET, [inside, outside])
    assert population.labels_read == []


def test_real_store_refuses_held_out_labels() -> None:
    with PublicStore(SAMPLE, read_only=True) as public:
        runs = public.dataset_runs(DATASET)
    held_out = [r for r, _, part in runs if part is PartitionName.EVALUATION]
    with pytest.raises(LabelAccessError):
        development_mechanisms(SAMPLE, DATASET, held_out[:1])


def test_a_mechanism_without_failures_is_an_error(population: Population) -> None:
    for run_id, fault in population.faults.items():
        if fault is FaultType.NOMINAL:
            population.verdicts[run_id] = "pass"
    with pytest.raises(ValueError, match="no_component"):
        _train(population)


def test_stored_model_scores_like_scikit_learn(population: Population, tmp_path: Path) -> None:
    result = _train(population)
    model = load_json(write_json(tmp_path / "model.json", result.model), type(result.model))
    assert model == result.model
    assert model.indicator_features, "the test needs a feature with missing values"
    names = list(model.feature_names)
    failed = [r for r in population.table.index if population.verdicts[str(r)] == "fail"]
    rows = population.table.loc[failed]
    rows = rows[rows["partition"] == "development"]
    reference = make_pipeline(
        SimpleImputer(strategy="median", add_indicator=True),
        StandardScaler(),
        LogisticRegression(C=model.regularisation, class_weight="balanced", max_iter=10_000),
    ).fit(rows[names], [mechanism_of(population.faults[str(r)]).value for r in rows.index])
    assert tuple(reference.classes_) == model.mechanisms
    np.testing.assert_allclose(
        model_scores(population.table, model),
        reference.predict_proba(population.table[names]),
        atol=1e-9,
    )


def test_supervised_diagnosis_ranks_every_failed_run(population: Population) -> None:
    model = _train(population).model
    result = diagnose_supervised(ROOT, DATASET, population.table, "spec", model)
    assert {d.run_id for d in result.diagnoses} == {
        r for r, verdict in population.verdicts.items() if verdict == "fail"
    }
    assert {h.status for d in result.diagnoses for h in d.hypotheses} == {FindingStatus.HYPOTHESIS}
    # Rows are scored independently, so the other rows must not matter.
    alone = population.table.loc[[result.diagnoses[0].run_id]]
    single = diagnose_supervised(ROOT, DATASET, alone, "spec", model).diagnoses[0]
    assert rankings_of(DiagnosisSet(**{**dict(result), "diagnoses": (single,)})) == {
        single.run_id: rankings_of(result)[single.run_id]
    }


def test_a_model_of_another_feature_specification_is_refused(population: Population) -> None:
    model = _train(population).model
    with pytest.raises(ValueError, match="feature specification"):
        diagnose_supervised(ROOT, DATASET, population.table, "other", model)
    with pytest.raises(ValueError, match="lacks model inputs"):
        model_scores(population.table.drop(columns=model.feature_names[0]), model)


def test_label_free_baseline_reads_no_label(population: Population) -> None:
    failed = next(r for r, verdict in population.verdicts.items() if verdict == "fail")
    linked = [f for features in LINKED_FEATURES.values() for f in features]
    population.table[linked] = population.table[linked].fillna(0.0)

    def first(values: dict[str, float]) -> Mechanism:
        population.table.loc[failed, linked] = [values.get(name, -1e3) for name in linked]
        diagnoses = diagnose_label_free(ROOT, DATASET, population.table)
        return rankings_of(diagnoses)[failed][0]

    assert first({}) is Mechanism.NO_COMPONENT
    for mechanism, features in LINKED_FEATURES.items():
        assert first({features[0]: 1e3}) is mechanism
    assert first({features[0]: np.nan}) is Mechanism.NO_COMPONENT
    assert population.labels_read == []


def test_label_free_baseline_needs_passing_runs_of_the_scenario_type(
    population: Population,
) -> None:
    failed = next(r for r, verdict in population.verdicts.items() if verdict == "fail")
    population.table.loc[failed, "scenario_type"] = "stop_and_go"
    with pytest.raises(ValueError, match="stop_and_go"):
        diagnose_label_free(ROOT, DATASET, population.table)


def _hypotheses(scores: list[float]) -> tuple[RankedHypothesis, ...]:
    return tuple(
        RankedHypothesis(rank=i, mechanism=m, score=s)
        for i, (m, s) in enumerate(zip(Mechanism, scores, strict=True), start=1)
    )


def test_an_invalid_ranking_is_rejected() -> None:
    good = _hypotheses([0.4, 0.3, 0.2, 0.1])

    def build(hypotheses: tuple[RankedHypothesis, ...]) -> Diagnosis:
        return Diagnosis(run_id="r", method=DiagnosisMethod.SUPERVISED, hypotheses=hypotheses)

    build(good)
    for bad in (good[:3], good[::-1], _hypotheses([0.1, 0.2, 0.3, 0.4]), (*good[:3], good[2])):
        with pytest.raises(ValidationError):
            build(bad)
    with pytest.raises(ValidationError):
        RankedHypothesis.model_validate_json(
            '{"rank": 1, "mechanism": "no_component", "score": 1.0, '
            '"status": "supported_contributing_factor"}'
        )


BRAKE, DISTANCE, SPEED, NOBODY = Mechanism


def _case(run: int, truth: Mechanism, *named: Mechanism) -> DiagnosisCase:
    return DiagnosisCase(f"r{run}", f"b{run}", "cut_in", truth, False, named)


def test_scores_match_a_hand_calculation() -> None:
    scores = score_cases(
        [
            _case(1, BRAKE, BRAKE, SPEED),
            _case(2, BRAKE, BRAKE, SPEED),
            _case(3, BRAKE, SPEED, BRAKE),
            _case(4, SPEED, BRAKE, NOBODY),
        ]
    )
    assert scores.top1 == pytest.approx(2 / 4)
    assert scores.top2 == pytest.approx(3 / 4)
    assert scores.recall == {"brake_actuation": pytest.approx(2 / 3), "relative_speed_sensing": 0}
    assert scores.balanced_accuracy == pytest.approx(1 / 3)
    assert scores.precision["brake_actuation"] == pytest.approx(2 / 3)
    assert scores.precision["distance_sensing"] is None
    assert scores.confusion["brake_actuation"]["relative_speed_sensing"] == 1
    low, high = scores.top1_interval
    assert 0.0 <= low <= scores.top1 <= high <= 1.0


def test_the_interval_treats_a_base_scenario_as_one_unit() -> None:
    cases = [_case(i, BRAKE, BRAKE if i < 20 else SPEED) for i in range(40)]
    grouped = [replace(c, base_scenario_id=f"b{i // 10}") for i, c in enumerate(cases)]
    narrow, wide = (score_cases(c).top1_interval for c in (cases, grouped))
    assert wide[1] - wide[0] > narrow[1] - narrow[0]


def test_one_named_mechanism_has_no_top2_and_no_cases_is_an_error() -> None:
    assert score_cases([_case(1, BRAKE, BRAKE)]).top2 is None
    with pytest.raises(ValueError, match="no failures"):
        score_cases([])


@pytest.fixture
def store(tmp_path: Path) -> Path:
    """A copy of the sample in which exactly the faulty runs fail."""
    root = tmp_path / "store"
    shutil.copytree(SAMPLE, root)
    with PublicStore(root) as public, GroundTruthStore(root, read_only=True) as private:
        for run_id, _, _ in public.dataset_runs(DATASET):
            faulty = private.load_label(run_id).fault.fault_type is not FaultType.NOMINAL
            public.connection.execute(
                "UPDATE runs SET verdict = ? WHERE run_id = ?",
                ["fail" if faulty else "pass", run_id],
            )
    return root


Command = Callable[..., int]


@pytest.fixture
def run(store: Path) -> Command:
    return lambda name, *extra: cli.main(
        [name, "--store", str(store), "--dataset", DATASET, *extra]
    )


def test_cases_join_labels_and_find_decisive_faults(store: Path) -> None:
    with PublicStore(store, read_only=True) as public:
        runs = [r for r, _, _ in public.dataset_runs(DATASET)]
    rankings = {r: tuple(Mechanism) for r in runs}
    cases = diagnosis_cases(store, DATASET, PartitionName.EVALUATION, rankings)
    assert len(cases) == 3
    assert all(c.fault_decisive and c.truth is not Mechanism.NO_COMPONENT for c in cases)
    with pytest.raises(ValueError, match="no diagnosis"):
        diagnosis_cases(store, DATASET, PartitionName.EVALUATION, {})


def test_scenario_type_reference_learns_from_development(store: Path) -> None:
    named = scenario_type_rankings(store, DATASET)
    with PublicStore(store, read_only=True) as public:
        kinds = {r: public.run_row(r)["scenario_type"] for r in named}
        parts = {r: part for r, _, part in public.dataset_runs(DATASET)}
    development = [r for r in named if parts[r] is PartitionName.DEVELOPMENT]
    truth = development_mechanisms(store, DATASET, development)
    by_kind = {kinds[r]: truth[r] for r in development}
    assert named == {r: (by_kind[kinds[r]],) for r in kinds}


def test_commands_end_to_end(
    store: Path,
    run: Command,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    population: Population,
) -> None:
    trained = _train(population)
    monkeypatch.undo()  # the commands below use the real stores
    _, manifest = restricted_feature_table(store, DATASET)
    model = trained.model.model_copy(update={"feature_spec_hash": manifest.spec_hash})
    monkeypatch.setattr(cli, "train_diagnosis_model", lambda *_: replace(trained, model=model))
    report = tmp_path / "report.md"

    assert run("train-diagnosis") == cli.EXIT_OK
    assert "<- selected" in capsys.readouterr().out
    labels = store / "ground_truth"
    labels.rename(store / "hidden")  # diagnosing must work without the hidden half
    assert run("diagnose") == cli.EXIT_OK
    (store / "hidden").rename(labels)
    stored = load_json(diagnoses_path(store, DATASET, DiagnosisMethod.SUPERVISED), DiagnosisSet)
    assert len(stored.diagnoses) == 9
    capsys.readouterr()
    assert run("diagnose", "--run", stored.diagnoses[0].run_id) == cli.EXIT_OK
    assert capsys.readouterr().out.count("hypothesis") == 2 * len(Mechanism)
    assert run("diagnose", "--run", "nope") == cli.EXIT_INVALID_INPUT

    assert run("score-diagnosis", "--report", str(report)) == cli.EXIT_OK
    text = report.read_text(encoding="utf-8")
    assert stored.source_hash in text
    assert "seed 20261217, configuration hash" in text
    assert "## Evaluation partition" in text
    scores = json.loads((labels / "diagnosis" / DATASET / "scores.json").read_text("utf-8"))
    assert set(scores) == {"validation", "evaluation"}
    assert scores["evaluation"]["supervised"]["all failures"]["run_count"] == 3
    public_files = {p.name for p in model_path(store, DATASET).parent.iterdir()}
    assert public_files == {"model.json", "supervised.json", "label_free.json"}


def test_commands_report_missing_steps_and_unusable_data(
    run: Command, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    for command, message in (
        ("diagnose", "run `train-diagnosis` first"),
        ("score-diagnosis", "run `diagnose` first"),
        ("train-diagnosis", "no development failure to learn from"),
    ):
        assert run(command) == cli.EXIT_INVALID_INPUT
        assert message in capsys.readouterr().err
    for arguments in (
        ["diagnose", "--store", str(tmp_path / "none")],
        ["diagnose", "--store", str(SAMPLE), "--dataset", "other"],
    ):
        assert cli.main(arguments) == cli.EXIT_INVALID_INPUT
        assert "error:" in capsys.readouterr().err
