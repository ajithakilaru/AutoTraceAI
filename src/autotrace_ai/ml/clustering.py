"""Unsupervised clustering of failed runs over public or assisted features.

The clustering module is blind: it reads only public feature tables, public verdicts,
scenario metadata and the public half of a store. Hidden fault labels are not imported
and are never used to fit or select a model.

K-Means is predictive: it is fitted on development failures and assigns validation and
evaluation failures. HDBSCAN is transductive in scikit-learn: it is fitted on the
development, validation and evaluation failures together, so its evaluation labels are
held-out clustering assignments, not predictive assignments to unseen rows.
"""

from dataclasses import dataclass
from importlib.metadata import version
from pathlib import Path
from typing import Final

import numpy as np
import numpy.typing as npt
import pandas as pd
from sklearn.cluster import HDBSCAN, KMeans
from sklearn.decomposition import PCA
from sklearn.metrics import adjusted_rand_score, silhouette_score

from autotrace_ai import __version__
from autotrace_ai.ml.pipeline import feature_columns
from autotrace_ai.ml.preprocessing import DevelopmentPreprocessor
from autotrace_ai.schemas.clustering import (
    ClusteringAssignment,
    ClusteringConfig,
    ClusteringFeatureSet,
    ClusteringMethod,
    ClusteringModelMetadata,
    ClusteringResult,
    ClusterProfile,
)
from autotrace_ai.schemas.safety import Verdict
from autotrace_ai.storage.layout import StoreLayout
from autotrace_ai.storage.public import PublicStore

LIBRARIES: Final = ("numpy", "pandas", "scikit-learn", "pyarrow")
"""Libraries whose versions are stored with a clustering result."""


class ClusteringError(ValueError):
    """The failed runs of a dataset cannot be clustered, for example because of too few."""


@dataclass(frozen=True)
class _Prepared:
    table: pd.DataFrame
    preprocessor: DevelopmentPreprocessor
    dev_ids: tuple[str, ...]
    validation_ids: tuple[str, ...]
    evaluation_ids: tuple[str, ...]
    dev_values: npt.NDArray[np.float64]
    validation_values: npt.NDArray[np.float64]
    evaluation_values: npt.NDArray[np.float64]


def software_versions() -> dict[str, str]:
    """Return package and library versions stored with clustering metadata."""
    return {"autotrace-ai": __version__, **{name: version(name) for name in LIBRARIES}}


def _failed_run_ids(root: Path, dataset: str, table: pd.DataFrame) -> tuple[str, ...]:
    with PublicStore(root, read_only=True) as store:
        failed = [
            run_id
            for run_id in table.index
            if Verdict(store.run_row(str(run_id))["verdict"]) is Verdict.FAIL
        ]
    return tuple(sorted(failed))


def _prepare(
    root: Path,
    dataset: str,
    table: pd.DataFrame,
) -> _Prepared:
    failed_ids = _failed_run_ids(root, dataset, table)
    failed = table.loc[list(failed_ids)]
    dev = failed[failed["partition"] == "development"]
    validation = failed[failed["partition"] == "validation"]
    evaluation = failed[failed["partition"] == "evaluation"]
    if len(dev) < 2:
        raise ClusteringError("at least two development failed runs are required")
    if len(validation) < 2:
        raise ClusteringError("at least two validation failed runs are required")
    if len(evaluation) < 2:
        raise ClusteringError("at least two evaluation failed runs are required")
    preprocessor = DevelopmentPreprocessor().fit(table)
    return _Prepared(
        table=failed,
        preprocessor=preprocessor,
        dev_ids=tuple(str(run_id) for run_id in dev.index),
        validation_ids=tuple(str(run_id) for run_id in validation.index),
        evaluation_ids=tuple(str(run_id) for run_id in evaluation.index),
        dev_values=preprocessor.transform(dev),
        validation_values=preprocessor.transform(validation),
        evaluation_values=preprocessor.transform(evaluation),
    )


def _pca_candidates(values: npt.NDArray[np.float64], candidates: tuple[int, ...]) -> list[int]:
    maximum = min(values.shape[1], values.shape[0])
    return sorted({dimension for dimension in candidates if 2 <= dimension <= maximum})


def _silhouette(labels: npt.NDArray[np.int64], values: npt.NDArray[np.float64]) -> float:
    unique = np.unique(labels)
    if len(unique) < 2 or len(unique) >= len(values):
        return float("-inf")
    return float(silhouette_score(values, labels))


def _hdbscan_silhouette(
    labels: npt.NDArray[np.int64], values: npt.NDArray[np.float64]
) -> tuple[float, float]:
    non_noise = labels != -1
    selected = labels[non_noise]
    unique = np.unique(selected)
    if len(unique) < 2 or len(selected) < 3:
        return float("-inf"), float("nan")
    score = float(silhouette_score(values[non_noise], selected))
    noise_rate = float(np.mean(~non_noise))
    return score, noise_rate


def _select_kmeans(
    prepared: _Prepared,
    config: ClusteringConfig,
) -> tuple[int, int, PCA, npt.NDArray[np.float64], npt.NDArray[np.float64]]:
    best: tuple[float, int, int, PCA, npt.NDArray[np.float64], npt.NDArray[np.float64]] | None = (
        None
    )
    dimensions = _pca_candidates(prepared.dev_values, config.pca_components)
    if not dimensions:
        raise ClusteringError("no PCA dimension candidate is valid for the development failures")
    for dimension in dimensions:
        pca = PCA(n_components=dimension, svd_solver="full")
        dev = pca.fit_transform(prepared.dev_values)
        validation = pca.transform(prepared.validation_values)
        combined = np.vstack((dev, validation))
        for k in config.kmeans_k:
            if k < 2 or k >= len(combined):
                continue
            model = KMeans(n_clusters=k, n_init=20, random_state=config.random_seed)
            labels = model.fit_predict(combined)
            score = _silhouette(labels, combined)
            candidate = (score, -k, -dimension, pca, dev, validation)
            if best is None or candidate[:3] > best[:3]:
                best = candidate
    if best is None:
        raise ClusteringError("no valid K-Means parameter candidate")
    _, _, _, pca, dev, validation = best
    return int(-best[1]), int(-best[2]), pca, dev, validation


def _select_hdbscan(
    prepared: _Prepared,
    config: ClusteringConfig,
) -> tuple[int, int, int | None, PCA, npt.NDArray[np.float64], npt.NDArray[np.float64]]:
    best: (
        tuple[
            float,
            int,
            int,
            int,
            int | None,
            PCA,
            npt.NDArray[np.float64],
            npt.NDArray[np.float64],
        ]
        | None
    ) = None
    dimensions = _pca_candidates(prepared.dev_values, config.pca_components)
    if not dimensions:
        raise ClusteringError("no PCA dimension candidate is valid for the development failures")
    for dimension in dimensions:
        pca = PCA(n_components=dimension, svd_solver="full")
        dev = pca.fit_transform(prepared.dev_values)
        validation = pca.transform(prepared.validation_values)
        combined = np.vstack((dev, validation))
        for min_cluster_size in config.hdbscan_min_cluster_size:
            if min_cluster_size < 2 or min_cluster_size > len(combined):
                continue
            for min_samples in config.hdbscan_min_samples:
                if min_samples is not None and min_samples < 1:
                    continue
                model = HDBSCAN(
                    min_cluster_size=min_cluster_size,
                    min_samples=min_samples,
                    metric="euclidean",
                    cluster_selection_method="eom",
                    copy=False,
                )
                labels = model.fit_predict(combined)
                silhouette, noise_rate = _hdbscan_silhouette(labels, combined)
                if not np.isfinite(silhouette):
                    continue
                score = silhouette - 0.25 * noise_rate
                tie = -min_cluster_size, -dimension, -(min_samples or 0)
                candidate = (score, *tie, min_samples, pca, dev, validation)
                if best is None or candidate[:4] > best[:4]:
                    best = candidate
    if best is None:
        raise ClusteringError("no valid HDBSCAN parameter candidate")
    _, _, _, _, min_samples, pca, dev, validation = best
    return (
        int(-best[1]),
        int(-best[2]),
        min_samples,
        pca,
        dev,
        validation,
    )


def _kmeans_stability(
    prepared: _Prepared,
    dimension: int,
    k: int,
    repeats: int,
) -> float | None:
    pca = PCA(n_components=dimension, svd_solver="full")
    dev = pca.fit_transform(prepared.dev_values)
    evaluation = pca.transform(prepared.evaluation_values)
    labels: list[npt.NDArray[np.int64]] = []
    for seed in range(repeats):
        model = KMeans(n_clusters=k, n_init=20, random_state=seed)
        model.fit(dev)
        labels.append(model.predict(evaluation).astype(np.int64))
    if len(np.unique(labels[0])) < 2:
        return None
    scores = [
        adjusted_rand_score(labels[i], labels[j])
        for i in range(repeats)
        for j in range(i + 1, repeats)
    ]
    return float(np.mean(scores))


def _hdbscan_stability(
    values: npt.NDArray[np.float64],
    run_ids: tuple[str, ...],
    min_cluster_size: int,
    min_samples: int | None,
    repeats: int,
    seed: int,
) -> float | None:
    rng = np.random.default_rng(seed)
    baseline = HDBSCAN(
        min_cluster_size=min_cluster_size,
        min_samples=min_samples,
        metric="euclidean",
        cluster_selection_method="eom",
        copy=False,
    ).fit_predict(values)
    baseline_by_run = dict(zip(run_ids, baseline, strict=True))
    scores: list[float] = []
    for _ in range(repeats):
        sample = rng.choice(len(values), size=len(values), replace=True)
        model = HDBSCAN(
            min_cluster_size=min_cluster_size,
            min_samples=min_samples,
            metric="euclidean",
            cluster_selection_method="eom",
            copy=False,
        )
        sampled_labels = model.fit_predict(values[sample]).astype(np.int64)
        sampled_by_run: dict[str, int] = {}
        for run_id, label in zip((run_ids[index] for index in sample), sampled_labels, strict=True):
            sampled_by_run.setdefault(run_id, int(label))
        common = sorted(set(baseline_by_run) & set(sampled_by_run))
        if len(common) < 3:
            continue
        left = [baseline_by_run[run_id] for run_id in common]
        right = [sampled_by_run[run_id] for run_id in common]
        if len(np.unique(left)) < 2 or len(np.unique(right)) < 2:
            continue
        scores.append(adjusted_rand_score(left, right))
    return float(np.mean(scores)) if scores else None


def _profiles(
    table: pd.DataFrame,
    run_ids: tuple[str, ...],
    labels: npt.NDArray[np.int64],
    pca_values: npt.NDArray[np.float64],
) -> tuple[ClusterProfile, ...]:
    columns = feature_columns(table)
    profiles: list[ClusterProfile] = []
    for cluster_id in sorted(np.unique(labels)):
        selected = labels == cluster_id
        selected_ids = tuple(
            run_id for run_id, is_selected in zip(run_ids, selected, strict=True) if is_selected
        )
        centroid = pca_values[selected].mean(axis=0)
        distances = np.linalg.norm(pca_values[selected] - centroid, axis=1)
        representative = selected_ids[int(np.argmin(distances))]
        means = table.loc[list(selected_ids), columns].mean(axis=0, skipna=True)
        feature_mean = {
            name: 0.0 if not np.isfinite(value) else float(value) for name, value in means.items()
        }
        profiles.append(
            ClusterProfile(
                cluster_id=int(cluster_id),
                run_count=len(selected_ids),
                noise=bool(cluster_id == -1),
                representative_run_id=representative,
                feature_mean=feature_mean,
            )
        )
    return tuple(profiles)


def _result(
    dataset: str,
    feature_set: ClusteringFeatureSet,
    method: ClusteringMethod,
    config: ClusteringConfig,
    prepared: _Prepared,
    run_ids: tuple[str, ...],
    labels: npt.NDArray[np.int64],
    pca_values: npt.NDArray[np.float64],
    pca: PCA,
    selected_parameters: dict[str, int | float | str | None],
    fitted_ids: tuple[str, ...],
) -> ClusteringResult:
    selected_table = prepared.table.loc[list(run_ids)]
    assignments = tuple(
        ClusteringAssignment(
            run_id=run_id,
            cluster_id=int(cluster_id),
            noise=bool(cluster_id == -1),
            pca_coordinates=tuple(float(value) for value in pca_values[index]),
        )
        for index, (run_id, cluster_id) in enumerate(zip(run_ids, labels, strict=True))
    )
    metadata = ClusteringModelMetadata(
        dataset=dataset,
        feature_set=feature_set,
        method=method,
        config=config,
        selected_parameters=selected_parameters,
        preprocessing_fitted_run_ids=prepared.preprocessor.fitted_run_ids,
        fitted_run_ids=fitted_ids,
        evaluation_run_ids=prepared.evaluation_ids,
        explained_variance_ratio=tuple(float(value) for value in pca.explained_variance_ratio_),
        software_versions=software_versions(),
    )
    return ClusteringResult(
        metadata=metadata,
        assignments=assignments,
        profiles=_profiles(selected_table, run_ids, labels, pca_values),
    )


def cluster_dataset(
    root: Path,
    dataset: str,
    feature_set: ClusteringFeatureSet,
    method: ClusteringMethod,
    table: pd.DataFrame,
    config: ClusteringConfig | None = None,
) -> ClusteringResult:
    """Cluster failed runs and return assignments, profiles and model metadata.

    Raises:
        ClusteringError: If a partition has too few failed runs, or no parameter candidate
            gives at least two clusters.
    """
    config = config or ClusteringConfig()
    prepared = _prepare(root, dataset, table)
    if method is ClusteringMethod.KMEANS:
        k, dimension, pca, _, _ = _select_kmeans(prepared, config)
        model = KMeans(n_clusters=k, n_init=20, random_state=config.random_seed)
        model.fit(pca.transform(prepared.dev_values))
        evaluation = pca.transform(prepared.evaluation_values)
        labels = model.predict(evaluation).astype(np.int64)
        run_ids = prepared.evaluation_ids
        selected_parameters: dict[str, int | float | str | None] = {
            "pca_components": dimension,
            "k": k,
        }
        stability = _kmeans_stability(prepared, dimension, k, config.stability_repeats)
        selected_parameters["cluster_stability"] = stability
        result = _result(
            dataset,
            feature_set,
            method,
            config,
            prepared,
            prepared.evaluation_ids,
            labels,
            evaluation,
            pca,
            selected_parameters,
            prepared.dev_ids,
        )
        return result

    min_cluster_size, dimension, min_samples, pca, _, _ = _select_hdbscan(prepared, config)
    combined_values = np.vstack(
        (
            pca.transform(prepared.dev_values),
            pca.transform(prepared.validation_values),
            pca.transform(prepared.evaluation_values),
        )
    )
    model = HDBSCAN(
        min_cluster_size=min_cluster_size,
        min_samples=min_samples,
        metric="euclidean",
        cluster_selection_method="eom",
        copy=False,
    )
    labels = model.fit_predict(combined_values).astype(np.int64)
    run_ids = prepared.dev_ids + prepared.validation_ids + prepared.evaluation_ids
    hdbscan_parameters: dict[str, int | float | str | None] = {
        "pca_components": dimension,
        "min_cluster_size": min_cluster_size,
        "min_samples": min_samples,
    }
    stability = _hdbscan_stability(
        combined_values,
        run_ids,
        min_cluster_size,
        min_samples,
        config.stability_repeats,
        config.random_seed,
    )
    hdbscan_parameters["cluster_stability"] = stability
    result = _result(
        dataset,
        feature_set,
        method,
        config,
        prepared,
        run_ids,
        labels,
        combined_values,
        pca,
        hdbscan_parameters,
        run_ids,
    )
    return result


def clustering_path(
    root: Path,
    dataset: str,
    feature_set: ClusteringFeatureSet,
    method: ClusteringMethod,
) -> Path:
    """Return the JSON path of a clustering result."""
    half = (
        StoreLayout(root).public_dir
        if feature_set is ClusteringFeatureSet.RESTRICTED
        else StoreLayout(root).private_dir
    )
    return half / "clustering" / dataset / f"{feature_set.value}-{method.value}.json"


def write_clustering_result(
    root: Path,
    dataset: str,
    feature_set: ClusteringFeatureSet,
    method: ClusteringMethod,
    result: ClusteringResult,
) -> Path:
    """Write a clustering result and assignment table atomically."""
    path = clustering_path(root, dataset, feature_set, method)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + ".tmp")
    temporary.write_text(result.model_dump_json(indent=2) + "\n", encoding="utf-8")
    temporary.replace(path)
    assignment_path = path.with_suffix(".parquet")
    temporary = assignment_path.with_name(assignment_path.name + ".tmp")
    rows = [assignment.model_dump(mode="json") for assignment in result.assignments]
    pd.DataFrame(rows).to_parquet(temporary, engine="pyarrow", index=False)
    temporary.replace(assignment_path)
    return path


def read_clustering_result(path: Path) -> ClusteringResult:
    """Read a clustering result from JSON."""
    return ClusteringResult.model_validate_json(path.read_text(encoding="utf-8"))
