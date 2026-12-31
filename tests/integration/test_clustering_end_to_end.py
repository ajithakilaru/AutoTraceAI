"""The `cluster` and `autoencoder` commands, end to end on a copy of the sample store.

The sample has too few failed runs to cluster, so these tests treat all of its 18 runs as
failed. Everything else is the real pipeline. The scores mean nothing at this size.
"""

import importlib.util
import json
import shutil
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from sklearn.metrics import silhouette_score

from autotrace_ai import cli
from autotrace_ai.benchmarks.clustering import (
    benchmark_clustering,
    benchmark_path,
    embedding_benchmark_path,
    load_benchmark_json,
)
from autotrace_ai.ml import clustering
from autotrace_ai.ml.assisted import assisted_feature_table
from autotrace_ai.ml.pipeline import restricted_feature_table
from autotrace_ai.schemas.clustering import (
    ClusteringConfig,
    ClusteringFeatureSet,
    ClusteringMethod,
)
from tests.conftest import REPO_ROOT

SAMPLE = REPO_ROOT / "datasets" / "sample"
DATASET = "sample_v1"
needs_torch = pytest.mark.skipif(
    importlib.util.find_spec("torch") is None, reason="needs the optional cpu extra"
)


@pytest.fixture
def store(tmp_path: Path) -> Path:
    shutil.copytree(SAMPLE, tmp_path / "store")
    return tmp_path / "store"


@pytest.fixture
def all_failed(monkeypatch: pytest.MonkeyPatch) -> None:
    def every_run(root: Path, dataset: str, table: pd.DataFrame) -> tuple[str, ...]:
        return tuple(sorted(str(run_id) for run_id in table.index))

    monkeypatch.setattr(clustering, "_failed_run_ids", every_run)


def test_only_failed_runs_are_clustered() -> None:
    table, _ = restricted_feature_table(SAMPLE, DATASET, write=False)
    assert len(clustering._failed_run_ids(SAMPLE, DATASET, table)) == 5


@pytest.mark.parametrize("method", ClusteringMethod)
def test_cluster_dataset_scores_held_out_runs_in_the_clustering_space(
    store: Path, all_failed: None, method: ClusteringMethod
) -> None:
    table, _ = assisted_feature_table(store, DATASET)
    config = ClusteringConfig(pca_components=(4,), hdbscan_min_cluster_size=(2,))
    arguments = (store, DATASET, ClusteringFeatureSet.ASSISTED, method, table, config)
    result = clustering.cluster_dataset(*arguments)
    assert result == clustering.cluster_dataset(*arguments)
    assert {len(a.pca_coordinates) for a in result.assignments} == {4}

    held_out = set(table.index[table["partition"] == "evaluation"])
    assert set(result.metadata.evaluation_run_ids) == held_out
    if method is ClusteringMethod.KMEANS:
        assert not held_out & set(result.metadata.fitted_run_ids)
    assert not held_out & set(result.metadata.preprocessing_fitted_run_ids)

    scope = benchmark_clustering(store, DATASET, result).scopes[0]
    rows = [a for a in result.assignments if a.run_id in held_out and not a.noise]
    labels = [a.cluster_id for a in rows]
    if 2 <= len(set(labels)) < len(labels):
        points = np.array([a.pca_coordinates for a in rows])
        assert scope.silhouette == pytest.approx(silhouette_score(points, labels))
    else:
        assert scope.silhouette is None


def _run(command: str, store: Path, folder: Path, *extra: str) -> int:
    report, plots = str(folder / f"{command}.md"), str(folder / command)
    return cli.main([command, "--store", str(store), "--report", report, "--plots", plots, *extra])


@pytest.mark.parametrize(
    ("feature_set", "method"), [("restricted", "both"), ("assisted", "kmeans")]
)
def test_cluster_command_writes_report_plots_and_private_scores(
    store: Path, all_failed: None, tmp_path: Path, feature_set: str, method: str
) -> None:
    options = ("--feature-set", feature_set, "--method", method)
    assert _run("cluster", store, tmp_path, *options) == cli.EXIT_OK
    report = (tmp_path / "cluster.md").read_text(encoding="utf-8")
    assert "Command: `uv run autotrace-ai cluster --dataset sample_v1" in report
    assert str(tmp_path) not in report
    for used in ClusteringMethod if method == "both" else (ClusteringMethod(method),):
        assert f"**{feature_set} / {used.value}:**" in report
        assert (tmp_path / "cluster" / f"{feature_set}-{used.value}.pca.png").is_file()
        path = benchmark_path(store, DATASET, ClusteringFeatureSet(feature_set), used)
        assert load_benchmark_json(path).method is used
    assert not list((store / "public").rglob("*.benchmark.json"))


def test_cluster_command_explains_too_few_failures(
    store: Path, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    assert _run("cluster", store, tmp_path) == cli.EXIT_INVALID_INPUT
    assert "error: cannot cluster sample_v1: at least two" in capsys.readouterr().err


@needs_torch
def test_autoencoder_command_compares_every_seed_with_engineered_features(
    store: Path, all_failed: None, tmp_path: Path
) -> None:
    options = ("--epochs", "2", "--seeds", "0", "1", "--checkpoint-dir", str(tmp_path / "models"))
    assert _run("cluster", store, tmp_path, "--method", "kmeans") == cli.EXIT_OK
    assert _run("autoencoder", store, tmp_path, "--method", "kmeans", *options) == cli.EXIT_OK
    report = (tmp_path / "autoencoder.md").read_text(encoding="utf-8")
    assert "Training seeds: 0, 1" in report
    for kind in ("restricted", "assisted"):
        assert f"| {kind} | kmeans | engineered |" in report
        assert (tmp_path / "models" / f"{kind}.pt").is_file()
        stored = embedding_benchmark_path(store, DATASET, kind, ClusteringMethod.KMEANS)
        assert set(json.loads(stored.read_text(encoding="utf-8"))) == {"0", "1"}


@needs_torch
def test_autoencoder_command_stops_before_training_on_an_outdated_benchmark(
    store: Path, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    path = benchmark_path(store, DATASET, ClusteringFeatureSet.RESTRICTED, ClusteringMethod.KMEANS)
    path.parent.mkdir(parents=True)
    path.write_text("{}", encoding="utf-8")
    models = tmp_path / "models"
    code = _run("autoencoder", store, tmp_path, "--checkpoint-dir", str(models))
    assert code == cli.EXIT_INVALID_INPUT
    assert "older format" in capsys.readouterr().err
    assert not models.exists()
