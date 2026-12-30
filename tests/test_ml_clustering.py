"""Tests for unsupervised failure clustering and its benchmark evaluator."""

from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from autotrace_ai.benchmarks.clustering import (
    ClusteringBenchmark,
    ScopeMetrics,
    _metrics,
    _purity,
    render_report,
)
from autotrace_ai.ml.clustering import (
    _hdbscan_silhouette,
    _Prepared,
    _select_hdbscan,
    _select_kmeans,
    read_clustering_result,
    software_versions,
    write_clustering_result,
)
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


def _prepared() -> _Prepared:
    rng = np.random.default_rng(4)
    points = np.vstack(
        (
            rng.normal((-2.0, -2.0), 0.2, (12, 2)),
            rng.normal((2.0, 2.0), 0.2, (12, 2)),
        )
    )
    rows = [
        {
            "run_id": f"r{i}",
            "base_scenario_id": f"b{i // 4}",
            "partition": "development" if i < 12 else "validation",
            "scenario_type": "cut_in",
            "sample_count": 100,
            "duration_s": 10.0,
            "anchor_time_s": 2.0,
            "x_m": points[i, 0],
            "y_m": points[i, 1],
        }
        for i in range(24)
    ]
    table = pd.DataFrame(rows).set_index("run_id")
    return _Prepared(
        table=table,
        preprocessor=DevelopmentPreprocessor(),
        dev_ids=tuple(table.index[:12]),
        validation_ids=tuple(table.index[12:]),
        evaluation_ids=tuple(table.index[12:]),
        dev_values=points[:12],
        validation_values=points[12:],
        evaluation_values=points[12:],
    )


def test_kmeans_and_hdbscan_select_separate_parameters() -> None:
    prepared = _prepared()
    config = ClusteringConfig(
        pca_components=(2,),
        kmeans_k=(2,),
        hdbscan_min_cluster_size=(3,),
        hdbscan_min_samples=(1,),
    )
    k, dimension, _, _, _ = _select_kmeans(prepared, config)
    assert k == 2
    assert dimension == 2
    min_cluster_size, hdbscan_dimension, min_samples, _, _, _ = _select_hdbscan(prepared, config)
    assert min_cluster_size == 3
    assert hdbscan_dimension == 2
    assert min_samples == 1


def test_hdbscan_silhouette_rejects_one_cluster() -> None:
    values = np.array([[0.0, 0.0], [0.1, 0.1], [0.2, 0.2]])
    labels = np.zeros(3, dtype=np.int64)
    score, noise = _hdbscan_silhouette(labels, values)
    assert np.isneginf(score)
    assert np.isnan(noise)


def test_purity_counts_only_assigned_rows() -> None:
    labels = np.array([0, 0, 1, -1])
    truth = np.array(["a", "a", "b", "b"])
    assert _purity(labels, truth) == pytest.approx(1.0)


def test_metrics_handle_invalid_silhouette_and_single_truth_label() -> None:
    result = _metrics(
        "test",
        ("r0", "r1"),
        np.array([0, 0]),
        np.array([[0.0, 0.0], [0.1, 0.1]]),
        np.array(["nominal", "nominal"]),
        np.array(["cut_in", "cut_in"]),
        None,
    )
    assert result.silhouette is None
    assert result.fault_ari is None
    assert result.fault_nmi is None
    assert result.scenario_ari is None
    assert result.scenario_nmi is None


def test_clustering_result_round_trip(tmp_path: Path) -> None:
    result = ClusteringResult(
        metadata=ClusteringModelMetadata(
            dataset="toy",
            feature_set=ClusteringFeatureSet.RESTRICTED,
            method=ClusteringMethod.KMEANS,
            config=ClusteringConfig(),
            selected_parameters={"pca_components": 2, "k": 2},
            preprocessing_fitted_run_ids=("r0",),
            fitted_run_ids=("r0",),
            evaluation_run_ids=("r1",),
            explained_variance_ratio=(0.9, 0.1),
            software_versions=software_versions(),
        ),
        assignments=(
            ClusteringAssignment(run_id="r1", cluster_id=0, noise=False, pca_x=1.0, pca_y=2.0),
        ),
        profiles=(
            ClusterProfile(
                cluster_id=0,
                run_count=1,
                noise=False,
                representative_run_id="r1",
                feature_mean={"x_m": 1.0},
            ),
        ),
    )
    path = write_clustering_result(
        tmp_path,
        "toy",
        ClusteringFeatureSet.RESTRICTED,
        ClusteringMethod.KMEANS,
        result,
    )
    assert read_clustering_result(path) == result
    assert path.with_suffix(".parquet").is_file()


def test_report_documents_transductive_hdbscan_and_noise() -> None:
    benchmark = ClusteringBenchmark(
        dataset="toy",
        feature_set=ClusteringFeatureSet.RESTRICTED,
        method=ClusteringMethod.HDBSCAN,
        evaluation_run_ids=("r0",),
        selected_parameters={"pca_components": 2, "min_cluster_size": 3},
        explained_variance_ratio=(0.9, 0.1),
        software_versions={"scikit-learn": "1.9.1"},
        scopes=(
            ScopeMetrics(
                scope="all_evaluation_failures",
                run_count=1,
                cluster_count=1,
                noise_rate=0.25,
                silhouette=None,
                fault_ari=None,
                fault_nmi=None,
                fault_purity=None,
                scenario_ari=None,
                scenario_nmi=None,
                cluster_stability=None,
            ),
        ),
    )
    report = render_report((benchmark,))
    assert "transductive" in report
    assert "not a correctness error" in report
