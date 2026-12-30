"""Rank candidate mechanisms of failed runs from the restricted features.

Two methods with the same output:

* **supervised**: a logistic regression, given as a ``DiagnosisModel``;
* **label-free**: for each component, how extreme its linked features are compared with
  passing development runs of the same scenario type. The links follow the rationale in
  ``docs/feature_catalog.md``. ``no_component`` has the constant score
  ``SUSPICION_LEVEL``, so a component ranks above it only if one of its features exceeds
  that share of the passing runs.

Each run is diagnosed on its own. Neither method uses that a dataset holds several runs of
the same scenario.
"""

from collections.abc import Mapping
from pathlib import Path
from typing import Final

import numpy as np
import numpy.typing as npt
import pandas as pd

from autotrace_ai.hashing import model_hash, sha256_hex
from autotrace_ai.schemas.dataset import PartitionName
from autotrace_ai.schemas.diagnosis import (
    Diagnosis,
    DiagnosisMethod,
    DiagnosisModel,
    DiagnosisSet,
    Mechanism,
    RankedHypothesis,
)
from autotrace_ai.schemas.safety import Verdict
from autotrace_ai.storage.layout import StoreLayout
from autotrace_ai.storage.public import PublicStore

LINKED_FEATURES: Final[dict[Mechanism, tuple[str, ...]]] = {
    Mechanism.BRAKE_ACTUATION: ("brake_command_residual_rms_mps2", "brake_response_delay_s"),
    Mechanism.DISTANCE_SENSING: ("distance_rate_residual_max_abs_mps",),
    Mechanism.RELATIVE_SPEED_SENSING: (
        "relative_speed_lag_s",
        "distance_rate_residual_median_abs_mps",
    ),
}
"""Features that each component malfunction should raise, for the label-free baseline."""

SUSPICION_LEVEL: Final = 0.9
"""Constant score of ``no_component`` in the label-free baseline. Chosen in advance."""


def runs_with_verdict(root: Path, table: pd.DataFrame, verdict: Verdict) -> list[str]:
    """Return the runs of a feature table that have a public verdict, in table order."""
    with PublicStore(root, read_only=True) as store:
        return [
            str(run_id)
            for run_id in table.index
            if Verdict(store.run_row(str(run_id))["verdict"]) is verdict
        ]


def _ranked(run_id: str, method: DiagnosisMethod, scores: Mapping[Mechanism, float]) -> Diagnosis:
    order = sorted(Mechanism, key=lambda mechanism: -scores[mechanism])  # ties: enum order
    return Diagnosis(
        run_id=run_id,
        method=method,
        hypotheses=tuple(
            RankedHypothesis(rank=rank, mechanism=mechanism, score=scores[mechanism])
            for rank, mechanism in enumerate(order, start=1)
        ),
    )


def model_scores(table: pd.DataFrame, model: DiagnosisModel) -> npt.NDArray[np.float64]:
    """Return the class scores of every row, one column per ``model.mechanisms``.

    Raises:
        ValueError: If the table lacks an input feature.
    """
    missing = [name for name in model.feature_names if name not in table.columns]
    if missing:
        raise ValueError(f"the feature table lacks model inputs: {missing}")
    raw = table[list(model.feature_names)].to_numpy(dtype=np.float64)
    absent = np.isnan(raw)
    indicators = absent[:, [model.feature_names.index(n) for n in model.indicator_features]]
    inputs = np.hstack((np.where(absent, np.array(model.imputation_values), raw), indicators))
    standardised = (inputs - np.array(model.means)) / np.array(model.scales)
    logits = standardised @ np.array(model.weights).T + np.array(model.intercepts)
    exponentials = np.exp(logits - logits.max(axis=1, keepdims=True))
    scores: npt.NDArray[np.float64] = exponentials / exponentials.sum(axis=1, keepdims=True)
    return scores


def diagnose_supervised(
    root: Path, dataset: str, table: pd.DataFrame, spec_hash: str, model: DiagnosisModel
) -> DiagnosisSet:
    """Rank the hypotheses of every failed run with a trained model.

    Raises:
        ValueError: If the model was trained on another feature specification.
    """
    if model.feature_spec_hash != spec_hash:
        raise ValueError("the model was trained on another feature specification; train it again")
    failed = runs_with_verdict(root, table, Verdict.FAIL)
    scores = model_scores(table.loc[failed], model) if failed else np.empty((0, len(Mechanism)))
    return DiagnosisSet(
        dataset=dataset,
        method=DiagnosisMethod.SUPERVISED,
        source_hash=model_hash(model),
        diagnoses=tuple(
            _ranked(
                run_id,
                DiagnosisMethod.SUPERVISED,
                {m: float(v) for m, v in zip(model.mechanisms, row, strict=True)},
            )
            for run_id, row in zip(failed, scores, strict=True)
        ),
    )


def _share_below(reference: npt.NDArray[np.float64], value: float) -> float:
    """Return the share of reference values below ``value``; ties count half."""
    below = np.count_nonzero(reference < value) + 0.5 * np.count_nonzero(reference == value)
    return float(below / len(reference))


def diagnose_label_free(root: Path, dataset: str, table: pd.DataFrame) -> DiagnosisSet:
    """Rank the hypotheses of every failed run without any fault label.

    Raises:
        ValueError: If a scenario type has no passing development run to compare with.
    """
    development = table[table["partition"] == PartitionName.DEVELOPMENT.value]
    passing = table.loc[runs_with_verdict(root, development, Verdict.PASS)]
    reference = {str(kind): rows for kind, rows in passing.groupby("scenario_type")}
    values = {
        feature: dict(zip(table.index, table[feature].to_numpy(dtype=np.float64), strict=True))
        for features in LINKED_FEATURES.values()
        for feature in features
    }
    diagnoses: list[Diagnosis] = []
    for run_id in runs_with_verdict(root, table, Verdict.FAIL):
        kind = str(table.at[run_id, "scenario_type"])
        if kind not in reference:
            raise ValueError(f"no passing development run of scenario type {kind}")
        scores = {Mechanism.NO_COMPONENT: SUSPICION_LEVEL}
        for mechanism, features in LINKED_FEATURES.items():
            shares = [0.0]
            for feature in features:
                value = float(values[feature][run_id])
                known = reference[kind][feature].dropna().to_numpy(dtype=np.float64)
                if np.isfinite(value) and len(known):
                    shares.append(_share_below(known, value))
            scores[mechanism] = max(shares)
        diagnoses.append(_ranked(run_id, DiagnosisMethod.LABEL_FREE, scores))
    settings = f"{SUSPICION_LEVEL}|{sorted((m.value, f) for m, f in LINKED_FEATURES.items())}"
    return DiagnosisSet(
        dataset=dataset,
        method=DiagnosisMethod.LABEL_FREE,
        source_hash=sha256_hex(settings),
        diagnoses=tuple(diagnoses),
    )


def diagnosis_dir(root: Path, dataset: str) -> Path:
    """Return the public folder of a dataset's diagnosis model and diagnoses."""
    return StoreLayout(root).public_dir / "diagnosis" / dataset


def model_path(root: Path, dataset: str) -> Path:
    """Return the path of the trained model of a dataset."""
    return diagnosis_dir(root, dataset) / "model.json"


def diagnoses_path(root: Path, dataset: str, method: DiagnosisMethod) -> Path:
    """Return the path of the stored diagnoses of a method."""
    return diagnosis_dir(root, dataset) / f"{method.value}.json"


def write_json(path: Path, model: DiagnosisModel | DiagnosisSet) -> Path:
    """Write a model or a set of diagnoses atomically."""
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + ".tmp")
    temporary.write_text(model.model_dump_json(indent=2) + "\n", encoding="utf-8")
    temporary.replace(path)
    return path
