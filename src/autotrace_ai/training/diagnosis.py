"""Train the supervised diagnosis model on development failures.

The penalty strength is selected by cross-validation inside the development partition,
with all runs of a base scenario in the same fold. Validation and evaluation labels are
never read here: :func:`development_mechanisms` refuses any run of another partition.
"""

from collections.abc import Sequence
from dataclasses import dataclass
from importlib.metadata import version
from pathlib import Path
from typing import Final

import numpy as np
import numpy.typing as npt
import pandas as pd
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import balanced_accuracy_score
from sklearn.preprocessing import StandardScaler

from autotrace_ai import __version__
from autotrace_ai.diagnosis.ranking import runs_with_verdict
from autotrace_ai.faults.injector import FAULT_COMPONENT
from autotrace_ai.ground_truth.faults import FaultType
from autotrace_ai.ml.pipeline import run_ids_hash
from autotrace_ai.ml.preprocessing import DevelopmentPreprocessor, development_rows, grouped_folds
from autotrace_ai.schemas.dataset import PartitionName
from autotrace_ai.schemas.diagnosis import DiagnosisModel, Mechanism
from autotrace_ai.schemas.safety import Verdict
from autotrace_ai.storage.private import GroundTruthStore
from autotrace_ai.storage.public import PublicStore

LIBRARIES: Final = ("numpy", "pandas", "scikit-learn")


class LabelAccessError(RuntimeError):
    """Training asked for the label of a run outside the development partition."""


@dataclass(frozen=True)
class TrainingConfig:
    """Settings of the training.

    Attributes:
        candidates: Inverse penalty strengths to choose from.
        folds: Grouped cross-validation folds inside the development partition.
    """

    candidates: tuple[float, ...] = (0.1, 1.0, 10.0)
    folds: int = 5


@dataclass(frozen=True)
class TrainingResult:
    """A trained model and how it was selected.

    Attributes:
        model: The model, fitted on every development failure.
        balanced_accuracy: Cross-validated balanced accuracy of each candidate.
        class_counts: Development failures per mechanism.
    """

    model: DiagnosisModel
    balanced_accuracy: dict[float, float]
    class_counts: dict[Mechanism, int]


def mechanism_of(fault_type: FaultType) -> Mechanism:
    """Return the public mechanism that a hidden fault type corresponds to."""
    component = FAULT_COMPONENT[fault_type]
    return Mechanism.NO_COMPONENT if component is None else Mechanism(component.value)


def development_mechanisms(
    root: Path, dataset: str, run_ids: Sequence[str]
) -> dict[str, Mechanism]:
    """Return the true mechanism of development runs.

    Raises:
        LabelAccessError: If any run is not in the dataset's development partition. No
            label is read in that case.
    """
    with PublicStore(root, read_only=True) as public:
        development = {
            run_id
            for run_id, _, partition in public.dataset_runs(dataset)
            if partition is PartitionName.DEVELOPMENT
        }
    outside = sorted(set(run_ids) - development)
    if outside:
        raise LabelAccessError(f"not development runs of {dataset}: {outside[:3]}")
    with GroundTruthStore(root, read_only=True) as private:
        return {r: mechanism_of(private.load_label(r).fault.fault_type) for r in run_ids}


def _fit(
    rows: pd.DataFrame, targets: npt.NDArray[np.str_], penalty: float
) -> tuple[DevelopmentPreprocessor, LogisticRegression]:
    preprocessor = DevelopmentPreprocessor().fit(rows)
    classifier = LogisticRegression(C=penalty, class_weight="balanced", max_iter=10_000)
    classifier.fit(preprocessor.transform(rows), targets)
    return preprocessor, classifier


def _cross_validate(
    rows: pd.DataFrame, targets: "pd.Series[str]", penalty: float, folds: int
) -> float:
    predicted = pd.Series("", index=rows.index, dtype=object)
    for training, held_out in grouped_folds(rows, folds):
        fitted = _fit(rows.loc[training], targets.loc[training].to_numpy(dtype=str), penalty)
        predicted.loc[held_out] = fitted[1].predict(fitted[0].transform(rows.loc[held_out]))
    return float(
        balanced_accuracy_score(targets.to_numpy(dtype=str), predicted.to_numpy(dtype=str))
    )


def train_diagnosis_model(
    root: Path,
    dataset: str,
    table: pd.DataFrame,
    spec_hash: str,
    config: TrainingConfig | None = None,
) -> TrainingResult:
    """Select and train a diagnosis model on the development failures of a dataset.

    Args:
        root: Experiment store directory.
        dataset: Dataset name.
        table: Its restricted feature table.
        spec_hash: Specification hash of that table.
        config: Training settings.

    Raises:
        ValueError: If a mechanism has no development failure to learn from.
    """
    config = config or TrainingConfig()
    development = development_rows(table)
    failed = runs_with_verdict(root, development, Verdict.FAIL)
    rows = development.loc[failed]
    targets = pd.Series(
        {r: m.value for r, m in development_mechanisms(root, dataset, failed).items()}, dtype=object
    )
    counts = {m: int((targets == m.value).sum()) for m in Mechanism}
    absent = [m.value for m, count in counts.items() if count == 0]
    if absent:
        raise ValueError(f"no development failure to learn from for: {', '.join(absent)}")

    scores = {c: _cross_validate(rows, targets, c, config.folds) for c in config.candidates}
    penalty = min(scores, key=lambda c: (-scores[c], c))  # ties: the stronger penalty
    preprocessor, classifier = _fit(rows, targets.to_numpy(dtype=str), penalty)
    imputer: SimpleImputer = preprocessor.pipeline.named_steps["impute"]
    scaler: StandardScaler = preprocessor.pipeline.named_steps["scale"]
    names = tuple(preprocessor.columns)
    model = DiagnosisModel(
        dataset=dataset,
        feature_spec_hash=spec_hash,
        feature_names=names,
        imputation_values=tuple(float(value) for value in imputer.statistics_),
        indicator_features=tuple(names[i] for i in imputer.indicator_.features_),
        means=tuple(float(value) for value in scaler.mean_),
        scales=tuple(float(value) for value in scaler.scale_),
        mechanisms=tuple(Mechanism(str(name)) for name in classifier.classes_),
        weights=tuple(tuple(float(value) for value in row) for row in classifier.coef_),
        intercepts=tuple(float(value) for value in classifier.intercept_),
        regularisation=penalty,
        training_run_ids_hash=run_ids_hash(sorted(failed)),
        training_run_count=len(failed),
        software_versions={"autotrace-ai": __version__, **{n: version(n) for n in LIBRARIES}},
    )
    return TrainingResult(model=model, balanced_accuracy=scores, class_counts=counts)
