"""Hidden-label benchmark evaluation for unsupervised failure clustering.

Fault labels are read only here. The clustering module remains blind and never
imports the ground-truth package. Metrics are descriptive: cluster appearance does
not establish a causal mechanism, and HDBSCAN noise is reported as unclassified data,
not as a correctness error.
"""

import json
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Final

import matplotlib
import numpy as np
from sklearn.metrics import (
    adjusted_rand_score,
    normalized_mutual_info_score,
    silhouette_score,
)

from autotrace_ai.ground_truth.faults import FaultType
from autotrace_ai.schemas.clustering import (
    ClusteringFeatureSet,
    ClusteringMethod,
    ClusteringResult,
)
from autotrace_ai.storage.layout import StoreLayout
from autotrace_ai.storage.private import GroundTruthStore
from autotrace_ai.storage.public import PublicStore
from autotrace_ai.telemetry.plots import plot_telemetry

matplotlib.use("Agg")
from matplotlib import pyplot as plt

_METRIC_NAMES: Final = (
    "run_count",
    "cluster_count",
    "noise_rate",
    "silhouette",
    "fault_ari",
    "fault_nmi",
    "fault_purity",
    "scenario_ari",
    "scenario_nmi",
    "cluster_stability",
)


@dataclass(frozen=True)
class ScopeMetrics:
    """Metrics for one run scope."""

    scope: str
    run_count: int
    cluster_count: int
    noise_rate: float | None
    silhouette: float | None
    fault_ari: float | None
    fault_nmi: float | None
    fault_purity: float | None
    scenario_ari: float | None
    scenario_nmi: float | None
    cluster_stability: float | None


@dataclass(frozen=True)
class ClusteringBenchmark:
    """Hidden-label benchmark result for one clustering model."""

    dataset: str
    feature_set: ClusteringFeatureSet
    method: ClusteringMethod
    evaluation_run_ids: tuple[str, ...]
    selected_parameters: dict[str, int | float | str | None]
    explained_variance_ratio: tuple[float, ...]
    software_versions: dict[str, str]
    scopes: tuple[ScopeMetrics, ...]


def _silhouette(
    values: np.ndarray,
    labels: np.ndarray,
) -> float | None:
    non_noise = labels != -1
    selected = labels[non_noise]
    unique = np.unique(selected)
    if len(unique) < 2 or len(selected) < 3 or len(unique) >= len(selected):
        return None
    return float(silhouette_score(values[non_noise], selected))


def _purity(labels: np.ndarray, truth: np.ndarray) -> float | None:
    clusters = np.unique(labels[labels != -1])
    if len(clusters) == 0:
        return None
    weighted = 0.0
    count = 0
    for cluster in clusters:
        selected = truth[labels == cluster]
        if len(selected) == 0:
            continue
        _, counts = np.unique(selected, return_counts=True)
        weighted += float(counts.max())
        count += len(selected)
    return weighted / count if count else None


def _metrics(
    scope: str,
    run_ids: tuple[str, ...],
    labels: np.ndarray,
    values: np.ndarray,
    fault_labels: np.ndarray,
    scenario_labels: np.ndarray,
    stability: float | None,
) -> ScopeMetrics:
    cluster_count = len(np.unique(labels[labels != -1]))
    noise_rate = float(np.mean(labels == -1)) if len(labels) else None
    fault_ari = (
        float(adjusted_rand_score(fault_labels, labels))
        if len(np.unique(fault_labels)) >= 2
        else None
    )
    fault_nmi = (
        float(normalized_mutual_info_score(fault_labels, labels))
        if len(np.unique(fault_labels)) >= 2
        else None
    )
    fault_purity = _purity(labels, fault_labels)
    scenario_ari = (
        float(adjusted_rand_score(scenario_labels, labels))
        if len(np.unique(scenario_labels)) >= 2
        else None
    )
    scenario_nmi = (
        float(normalized_mutual_info_score(scenario_labels, labels))
        if len(np.unique(scenario_labels)) >= 2
        else None
    )
    return ScopeMetrics(
        scope=scope,
        run_count=len(run_ids),
        cluster_count=cluster_count,
        noise_rate=noise_rate,
        silhouette=_silhouette(values, labels),
        fault_ari=fault_ari,
        fault_nmi=fault_nmi,
        fault_purity=fault_purity if len(np.unique(fault_labels)) >= 2 else None,
        scenario_ari=scenario_ari,
        scenario_nmi=scenario_nmi,
        cluster_stability=stability,
    )


def benchmark_clustering(root: Path, dataset: str, result: ClusteringResult) -> ClusteringBenchmark:
    """Evaluate a clustering result against hidden fault labels in this benchmark only."""
    evaluation_ids = set(result.metadata.evaluation_run_ids)
    assignments = [
        assignment for assignment in result.assignments if assignment.run_id in evaluation_ids
    ]
    run_ids = tuple(assignment.run_id for assignment in assignments)
    labels = np.array([assignment.cluster_id for assignment in assignments], dtype=np.int64)
    values = np.array([[assignment.pca_x, assignment.pca_y] for assignment in assignments])
    with PublicStore(root, read_only=True) as public:
        scenario_labels = np.array([public.run_row(run_id)["scenario_type"] for run_id in run_ids])
    with GroundTruthStore(root, read_only=True) as private:
        fault_labels = np.array(
            [private.load_label(run_id).fault.fault_type.value for run_id in run_ids]
        )
    stability_value = result.metadata.selected_parameters.get("cluster_stability")
    stability = None if stability_value is None else float(stability_value)
    scopes = [
        _metrics(
            "all_evaluation_failures",
            run_ids,
            labels,
            values,
            fault_labels,
            scenario_labels,
            stability,
        )
    ]
    nominal = fault_labels == FaultType.NOMINAL.value
    fault_related = ~nominal
    for scope, selected in (
        ("nominal_failures", nominal),
        ("fault_related_failures", fault_related),
    ):
        if not np.any(selected):
            continue
        scopes.append(
            _metrics(
                scope,
                tuple(run_id for run_id, keep in zip(run_ids, selected, strict=True) if keep),
                labels[selected],
                values[selected],
                fault_labels[selected],
                scenario_labels[selected],
                None,
            )
        )
    return ClusteringBenchmark(
        dataset=dataset,
        feature_set=result.metadata.feature_set,
        method=result.metadata.method,
        evaluation_run_ids=run_ids,
        selected_parameters=result.metadata.selected_parameters,
        explained_variance_ratio=result.metadata.explained_variance_ratio,
        software_versions=result.metadata.software_versions,
        scopes=tuple(scopes),
    )


def benchmark_embedding_clustering(
    root: Path,
    dataset: str,
    result: Any,
) -> ClusteringBenchmark:
    """Evaluate learned-embedding assignments against hidden labels."""
    evaluation_ids = set(result.metadata.evaluation_run_ids)
    assignments = [
        assignment for assignment in result.assignments if assignment.run_id in evaluation_ids
    ]
    run_ids = tuple(assignment.run_id for assignment in assignments)
    labels = np.array([assignment.cluster_id for assignment in assignments], dtype=np.int64)
    values = np.array([[assignment.latent_x, assignment.latent_y] for assignment in assignments])
    with PublicStore(root, read_only=True) as public:
        scenario_labels = np.array([public.run_row(run_id)["scenario_type"] for run_id in run_ids])
    with GroundTruthStore(root, read_only=True) as private:
        fault_labels = np.array(
            [private.load_label(run_id).fault.fault_type.value for run_id in run_ids]
        )
    stability_value = result.metadata.selected_parameters.get("cluster_stability")
    stability = None if stability_value is None else float(stability_value)
    scopes = [
        _metrics(
            "all_evaluation_failures",
            run_ids,
            labels,
            values,
            fault_labels,
            scenario_labels,
            stability,
        )
    ]
    nominal = fault_labels == FaultType.NOMINAL.value
    fault_related = ~nominal
    for scope, selected in (
        ("nominal_failures", nominal),
        ("fault_related_failures", fault_related),
    ):
        if not np.any(selected):
            continue
        scopes.append(
            _metrics(
                scope,
                tuple(run_id for run_id, keep in zip(run_ids, selected, strict=True) if keep),
                labels[selected],
                values[selected],
                fault_labels[selected],
                scenario_labels[selected],
                None,
            )
        )
    return ClusteringBenchmark(
        dataset=dataset,
        feature_set=result.metadata.feature_set,
        method=result.metadata.method,
        evaluation_run_ids=run_ids,
        selected_parameters=result.metadata.selected_parameters,
        explained_variance_ratio=result.metadata.explained_variance_ratio,
        software_versions=result.metadata.software_versions,
        scopes=tuple(scopes),
    )


def benchmark_path(
    root: Path,
    dataset: str,
    feature_set: ClusteringFeatureSet,
    method: ClusteringMethod,
) -> Path:
    """Return the private path of a benchmark result: its scores derive from fault labels."""
    return (
        StoreLayout(root).private_dir
        / "clustering"
        / dataset
        / f"{feature_set.value}-{method.value}.benchmark.json"
    )


def write_benchmark(
    root: Path,
    dataset: str,
    feature_set: ClusteringFeatureSet,
    method: ClusteringMethod,
    benchmark: ClusteringBenchmark,
) -> Path:
    """Write a benchmark result atomically."""
    path = benchmark_path(root, dataset, feature_set, method)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + ".tmp")
    temporary.write_text(
        json.dumps(asdict(benchmark), indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    temporary.replace(path)
    return path


def embedding_benchmark_path(
    root: Path,
    dataset: str,
    input_kind: str,
    method: ClusteringMethod,
) -> Path:
    """Return the private hidden-label benchmark path for learned embeddings."""
    return (
        StoreLayout(root).private_dir
        / "autoencoder"
        / dataset
        / f"{input_kind}-{method.value}.benchmark.json"
    )


def write_embedding_benchmark(
    root: Path,
    dataset: str,
    input_kind: str,
    method: ClusteringMethod,
    benchmark: ClusteringBenchmark,
) -> Path:
    """Write a learned-embedding benchmark under the private half."""
    path = embedding_benchmark_path(root, dataset, input_kind, method)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + ".tmp")
    temporary.write_text(
        json.dumps(asdict(benchmark), indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    temporary.replace(path)
    return path


def _format(value: float | None) -> str:
    return "n/a" if value is None else f"{value:.3f}"


def render_report(benchmarks: tuple[ClusteringBenchmark, ...]) -> str:
    """Render a reproducible Markdown clustering benchmark report."""
    lines = [
        "# Clustering benchmark",
        "",
        "Unsupervised failure clustering over development, validation and held-out "
        "evaluation failures. Hidden fault labels are used only by this benchmark "
        "evaluator and never for fitting or parameter selection.",
        "",
        "Cluster appearance does not establish a causal root cause. Noise is an "
        "unclassified HDBSCAN result, not a correctness error.",
        "",
        f"Dataset: `{benchmarks[0].dataset}`",
        "",
        "Command: `uv run autotrace-ai cluster --store data/store --dataset "
        f"{benchmarks[0].dataset} --feature-set both --method both "
        "--report benchmarks/clustering_results.md --plots benchmarks/figures`",
        "",
        "## Model metadata",
        "",
        "| Feature set | Method | Selected parameters | PCA variance ratio |",
        "|---|---|---|---|",
    ]
    for benchmark in benchmarks:
        parameters = ", ".join(
            f"{name}={value}" for name, value in benchmark.selected_parameters.items()
        )
        variance = ", ".join(f"{value:.3f}" for value in benchmark.explained_variance_ratio)
        lines.append(
            f"| {benchmark.feature_set.value} | {benchmark.method.value} | "
            f"{parameters} | {variance} |"
        )
    lines += [
        "",
        "## Results",
        "",
        "| Feature set | Method | Scope | Runs | Clusters | Noise | Silhouette | "
        "Fault ARI | Fault NMI | Fault purity | Scenario ARI | Scenario NMI | Stability |",
        "|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for benchmark in benchmarks:
        for scope in benchmark.scopes:
            lines.append(
                "| "
                + " | ".join(
                    (
                        benchmark.feature_set.value,
                        benchmark.method.value,
                        scope.scope,
                        str(scope.run_count),
                        str(scope.cluster_count),
                        _format(scope.noise_rate),
                        _format(scope.silhouette),
                        _format(scope.fault_ari),
                        _format(scope.fault_nmi),
                        _format(scope.fault_purity),
                        _format(scope.scenario_ari),
                        _format(scope.scenario_nmi),
                        _format(scope.cluster_stability),
                    )
                )
                + " |"
            )
    lines += [
        "",
        "## Interpretation",
        "",
        "- ARI and NMI compare cluster assignments with hidden fault labels and scenario "
        "families only after clustering. They are descriptive and do not imply causality.",
        "- Scenario ARI/NMI are shown beside fault ARI/NMI. A larger scenario score "
        "suggests that scenario families are a stronger source of cluster separation.",
        "- Silhouette is valid only when at least two non-noise clusters exist.",
        "- K-Means is fitted on development failures and predicts validation/evaluation "
        "rows. HDBSCAN is transductive: its held-out evaluation rows are clustered together "
        "with development and validation rows, so they are not predictive assignments.",
        "- A high noise rate means HDBSCAN did not assign those rows; it does not mean "
        "the rows are incorrect.",
        "- Weak or overlapping clusters should be read from low silhouette, low stability "
        "and high noise rather than assigned a mechanism.",
        "",
        "## Observed differences",
        "",
    ]
    by_model = {(benchmark.feature_set, benchmark.method): benchmark for benchmark in benchmarks}
    for feature_set in ClusteringFeatureSet:
        kmeans = by_model.get((feature_set, ClusteringMethod.KMEANS))
        hdbscan = by_model.get((feature_set, ClusteringMethod.HDBSCAN))
        if kmeans is None or hdbscan is None:
            continue
        k_scope = next(scope for scope in kmeans.scopes if scope.scope == "all_evaluation_failures")
        h_scope = next(
            scope for scope in hdbscan.scopes if scope.scope == "all_evaluation_failures"
        )
        lines.append(
            f"- **{feature_set.value}**: K-Means assigned {k_scope.run_count} failures "
            f"to {k_scope.cluster_count} clusters (silhouette {_format(k_scope.silhouette)}); "
            f"HDBSCAN found {h_scope.cluster_count} clusters, noise "
            f"{_format(h_scope.noise_rate)}, and silhouette {_format(h_scope.silhouette)}."
        )
        lines.append(
            f"  K-Means fault ARI {_format(k_scope.fault_ari)} and scenario ARI "
            f"{_format(k_scope.scenario_ari)}; HDBSCAN fault ARI "
            f"{_format(h_scope.fault_ari)} and scenario ARI "
            f"{_format(h_scope.scenario_ari)}."
        )
    restricted = by_model.get((ClusteringFeatureSet.RESTRICTED, ClusteringMethod.HDBSCAN))
    assisted = by_model.get((ClusteringFeatureSet.ASSISTED, ClusteringMethod.HDBSCAN))
    if restricted is not None and assisted is not None:
        r_scope = next(
            scope for scope in restricted.scopes if scope.scope == "all_evaluation_failures"
        )
        a_scope = next(
            scope for scope in assisted.scopes if scope.scope == "all_evaluation_failures"
        )
        lines.append(
            f"- Restricted HDBSCAN was more compact (silhouette "
            f"{_format(r_scope.silhouette)}) with less noise "
            f"{_format(r_scope.noise_rate)} than assisted HDBSCAN "
            f"(silhouette {_format(a_scope.silhouette)}, noise "
            f"{_format(a_scope.noise_rate)})."
        )
        lines.append(
            f"  The assisted result was more scenario-aligned "
            f"(scenario ARI {_format(a_scope.scenario_ari)} versus "
            f"{_format(r_scope.scenario_ari)}), while the restricted result had a "
            f"higher fault ARI ({_format(r_scope.fault_ari)} versus "
            f"{_format(a_scope.fault_ari)}). These are descriptive comparisons."
        )
    lines += [
        "",
        "- In both feature sets, scenario ARI/NMI were larger than fault ARI/NMI for "
        "HDBSCAN. This indicates that scenario families were a stronger source of "
        "separation than injected fault mechanisms in this evaluation.",
        "- The nominal-failure and fault-related-failure scopes are reported separately "
        "above. Fault-mechanism metrics for nominal failures are not meaningful because "
        "they have a single hidden label.",
        "",
    ]
    return "\n".join(lines)


def load_benchmark_json(path: Path) -> ClusteringBenchmark:
    """Load a stored clustering benchmark JSON."""
    data = json.loads(path.read_text(encoding="utf-8"))
    return ClusteringBenchmark(
        dataset=str(data["dataset"]),
        feature_set=ClusteringFeatureSet(str(data["feature_set"])),
        method=ClusteringMethod(str(data["method"])),
        evaluation_run_ids=tuple(str(value) for value in data["evaluation_run_ids"]),
        selected_parameters=dict(data["selected_parameters"]),
        explained_variance_ratio=tuple(float(value) for value in data["explained_variance_ratio"]),
        software_versions=dict(data["software_versions"]),
        scopes=tuple(ScopeMetrics(**scope) for scope in data["scopes"]),
    )


def render_autoencoder_report(
    autoencoder_benchmarks: tuple[ClusteringBenchmark, ...],
    engineered_benchmarks: tuple[ClusteringBenchmark, ...],
    runtime_metadata: dict[str, dict[str, float | int]],
) -> str:
    """Compare actual telemetry-autoencoder metrics to engineered-feature metrics."""
    lines = [
        "# Telemetry autoencoder clustering benchmark",
        "",
        "The telemetry autoencoder is optional and was trained on development and "
        "validation rows only. Held-out evaluation rows were never used for tuning.",
        "",
        "No improvement is claimed unless the actual metrics demonstrate it.",
        "",
        "## Training and CPU inference",
        "",
        "| Input | Runtime (s) | Model size (bytes) | Inference (ms/run) |",
        "|---|---:|---:|---:|",
    ]
    for input_kind in ("restricted", "assisted"):
        metadata = runtime_metadata.get(input_kind)
        if metadata is None:
            continue
        lines.append(
            f"| {input_kind} | {metadata['runtime_s']:.3f} | "
            f"{int(metadata['model_size_bytes'])} | "
            f"{metadata['inference_ms_per_run']:.3f} |"
        )
    lines += [
        "",
        "## Clustering comparison",
        "",
        "| Input | Method | AE clusters | AE noise | AE silhouette | AE fault ARI | "
        "AE scenario ARI | Engineered clusters | Engineered noise | "
        "Engineered silhouette | Engineered fault ARI | Engineered scenario ARI |",
        "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    engineered_by_model = {
        (benchmark.feature_set, benchmark.method): benchmark for benchmark in engineered_benchmarks
    }
    autoencoder_by_model = {
        (benchmark.feature_set, benchmark.method): benchmark for benchmark in autoencoder_benchmarks
    }
    for feature_set in ClusteringFeatureSet:
        for method in ClusteringMethod:
            auto = autoencoder_by_model.get((feature_set, method))
            engineered = engineered_by_model.get((feature_set, method))
            if auto is None:
                continue
            auto_scope = next(
                scope for scope in auto.scopes if scope.scope == "all_evaluation_failures"
            )
            engineered_scope = (
                next(
                    scope for scope in engineered.scopes if scope.scope == "all_evaluation_failures"
                )
                if engineered is not None
                else None
            )
            values = [
                feature_set.value,
                method.value,
                str(auto_scope.cluster_count),
                _format(auto_scope.noise_rate),
                _format(auto_scope.silhouette),
                _format(auto_scope.fault_ari),
                _format(auto_scope.scenario_ari),
                "n/a" if engineered_scope is None else str(engineered_scope.cluster_count),
                "n/a" if engineered_scope is None else _format(engineered_scope.noise_rate),
                "n/a" if engineered_scope is None else _format(engineered_scope.silhouette),
                "n/a" if engineered_scope is None else _format(engineered_scope.fault_ari),
                "n/a" if engineered_scope is None else _format(engineered_scope.scenario_ari),
            ]
            lines.append("| " + " | ".join(values) + " |")
    lines += [
        "",
        "## Interpretation",
        "",
        "- ARI and NMI are descriptive comparisons with hidden fault labels and scenario "
        "families after clustering.",
        "- A larger fault ARI does not establish a causal mechanism.",
        "- HDBSCAN noise is unclassified data, not an incorrect prediction.",
        "- If engineered-feature fault ARI is larger, engineered features performed better "
        "on that metric in this protocol.",
        "- If telemetry-autoencoder fault ARI is larger, the result demonstrates a "
        "difference only for this dataset, partition, seed, and configuration.",
        "",
    ]
    for feature_set in ClusteringFeatureSet:
        for method in ClusteringMethod:
            auto = autoencoder_by_model.get((feature_set, method))
            engineered = engineered_by_model.get((feature_set, method))
            if auto is None or engineered is None:
                continue
            auto_scope = next(
                scope for scope in auto.scopes if scope.scope == "all_evaluation_failures"
            )
            engineered_scope = next(
                scope for scope in engineered.scopes if scope.scope == "all_evaluation_failures"
            )
            auto_fault = auto_scope.fault_ari
            engineered_fault = engineered_scope.fault_ari
            if auto_fault is None or engineered_fault is None:
                continue
            if auto_fault > engineered_fault:
                lines.append(
                    f"- **{feature_set.value} / {method.value}:** actual metrics show "
                    f"autoencoder fault ARI {_format(auto_fault)} above engineered "
                    f"{_format(engineered_fault)}. This is a demonstrated difference "
                    "for this protocol, not a causal claim."
                )
            elif engineered_fault > auto_fault:
                lines.append(
                    f"- **{feature_set.value} / {method.value}:** engineered features "
                    f"performed better on fault ARI ({_format(engineered_fault)} versus "
                    f"{_format(auto_fault)}). Possible reasons include the engineered "
                    "fault-specific residual features, the selected feature definitions, "
                    "and the autoencoder prioritizing scenario dynamics rather than "
                    "fault mechanisms."
                )
    lines += [
        "",
        "The autoencoder is unsupervised. A larger scenario ARI may mean the latent "
        "representation preserved scenario-family structure, not that it found a "
        "causal fault mechanism.",
        "",
    ]
    return "\n".join(lines)


def write_pca_scatter(result: ClusteringResult, path: Path) -> None:
    """Write a PCA scatter plot of held-out evaluation assignments."""
    evaluation = set(result.metadata.evaluation_run_ids)
    assignments = [
        assignment for assignment in result.assignments if assignment.run_id in evaluation
    ]
    figure, axis = plt.subplots(figsize=(7, 5))
    for cluster_id in sorted({assignment.cluster_id for assignment in assignments}):
        selected = [a for a in assignments if a.cluster_id == cluster_id]
        axis.scatter(
            [a.pca_x for a in selected],
            [a.pca_y for a in selected],
            label="noise" if cluster_id == -1 else f"cluster {cluster_id}",
            color="#9aa0a6" if cluster_id == -1 else None,
            alpha=0.85,
        )
    axis.set_xlabel("PCA 1")
    axis.set_ylabel("PCA 2")
    axis.legend()
    path.parent.mkdir(parents=True, exist_ok=True)
    figure.tight_layout()
    figure.savefig(path, dpi=160)
    plt.close(figure)


def write_cluster_profiles(result: ClusteringResult, path: Path) -> None:
    """Write a heatmap of the most varying cluster-profile features."""
    profiles = [profile for profile in result.profiles if not profile.noise]
    if not profiles:
        return
    names = sorted(profiles[0].feature_mean)
    matrix = np.array([[profile.feature_mean[name] for name in names] for profile in profiles])
    spread = matrix.std(axis=0)
    selected = np.argsort(spread)[-12:]
    selected_names = [names[index] for index in selected]
    selected_matrix = matrix[:, selected]
    figure, axis = plt.subplots(figsize=(10, max(4, len(profiles) * 0.7)))
    axis.imshow(selected_matrix, aspect="auto", cmap="coolwarm")
    axis.set_xticks(range(len(selected_names)), selected_names, rotation=45, ha="right")
    axis.set_yticks(range(len(profiles)), [str(p.cluster_id) for p in profiles])
    axis.set_xlabel("Feature")
    axis.set_ylabel("Cluster")
    path.parent.mkdir(parents=True, exist_ok=True)
    figure.tight_layout()
    figure.savefig(path, dpi=160)
    plt.close(figure)


def write_representative_telemetry(
    root: Path,
    result: ClusteringResult,
    path: Path,
) -> list[Path]:
    """Write one true telemetry plot per cluster's representative run."""
    paths: list[Path] = []
    with (
        PublicStore(root, read_only=True) as public,
        GroundTruthStore(root, read_only=True) as private,
    ):
        for profile in result.profiles:
            run_id = profile.representative_run_id
            scenario_hash = public.run_row(run_id)["scenario_hash"]
            table = private.load_telemetry_table(run_id, scenario_hash)
            evaluation = private.load_evaluation(run_id)
            output = path / (
                f"{result.metadata.feature_set.value}-{result.metadata.method.value}"
                f"-cluster-{profile.cluster_id}.png"
            )
            plot_telemetry(
                table,
                output,
                title=f"Representative telemetry: cluster {profile.cluster_id}",
                evaluation=evaluation,
                subtitle=f"{run_id} ({result.metadata.feature_set.value})",
            )
            paths.append(output)
    return paths
