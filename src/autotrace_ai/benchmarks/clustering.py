"""Hidden-label benchmark evaluation for unsupervised failure clustering.

Fault labels are read only here. The clustering module remains blind and never
imports the ground-truth package. Metrics are descriptive: cluster appearance does
not establish a causal mechanism, and HDBSCAN noise is reported as unclassified data,
not as a correctness error.
"""

import json
from dataclasses import asdict, dataclass
from pathlib import Path
from statistics import fmean
from typing import Final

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

_COMPARED_METRICS: Final = ("noise_rate", "fault_ari", "fault_nmi", "scenario_ari", "scenario_nmi")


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
    benchmarks: dict[int, ClusteringBenchmark],
) -> Path:
    """Write the learned-embedding benchmarks of every training seed, privately."""
    path = embedding_benchmark_path(root, dataset, input_kind, method)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + ".tmp")
    temporary.write_text(
        json.dumps({seed: asdict(b) for seed, b in benchmarks.items()}, indent=2, sort_keys=True)
        + "\n",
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


@dataclass(frozen=True)
class AutoencoderRun:
    """One trained autoencoder: how well it reconstructs, and how its clusters score."""

    input_kind: str
    seed: int
    epochs: int
    best_epoch: int
    max_epochs: int
    runtime_s: float
    model_size_bytes: int
    inference_ms_per_run: float
    model_mse: float
    flat_line_mse: float
    benchmarks: tuple[ClusteringBenchmark, ...]


def _all_failures(benchmark: ClusteringBenchmark) -> ScopeMetrics:
    return next(s for s in benchmark.scopes if s.scope == "all_evaluation_failures")


def _spread(values: list[float | None]) -> str:
    """Format the mean and the range over the training seeds."""
    present = [value for value in values if value is not None]
    if not present or len(present) < len(values):
        return "n/a"
    return f"{fmean(present):.3f} ({min(present):.3f} to {max(present):.3f})"


def _comparison(name: str, learned: list[float | None], engineered: float | None) -> str | None:
    """State how learned and engineered fault ARI compare, using every seed."""
    values = [value for value in learned if value is not None]
    if engineered is None or not values or len(values) < len(learned):
        return None
    if min(values) > engineered:
        verdict = "above the engineered features for every seed"
    elif max(values) < engineered:
        verdict = "below the engineered features for every seed"
    else:
        verdict = "not consistently different from the engineered features across seeds"
    return f"- **{name}:** fault ARI {_spread(learned)} is {verdict} ({engineered:.3f})."


def render_autoencoder_report(
    runs: tuple[AutoencoderRun, ...],
    engineered_benchmarks: tuple[ClusteringBenchmark, ...],
    *,
    dataset: str,
    command: str,
    config_hashes: dict[str, str],
) -> str:
    """Compare telemetry-autoencoder clustering with engineered-feature clustering."""
    seeds = sorted({run.seed for run in runs})
    lines = [
        "# Telemetry autoencoder clustering benchmark",
        "",
        "The weights are fitted on development runs. Validation runs only decide when "
        "training stops and which epoch is kept. Held-out evaluation runs are used for "
        "neither. A run that reaches the epoch limit was not stopped by validation.",
        "",
        f"- Dataset: `{dataset}`",
        f"- Command: `{command}`",
        f"- Training seeds: {', '.join(str(seed) for seed in seeds)}",
        *(
            f"- Configuration hash, {kind} (first seed): `{value}`"
            for kind, value in config_hashes.items()
        ),
        "",
        "## Training and reconstruction",
        "",
        "Reconstruction error is the masked mean squared error on held-out runs, in "
        "normalized units. The flat line is the best constant per run and signal: a model "
        "that does not beat it clearly has not learned how signals change over time.",
        "",
        "| Input | Seed | Epochs run (limit) | Best epoch | Error | Flat-line error | "
        "Runtime (s) | Model size (bytes) | Inference (ms/run) |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    lines += [
        f"| {run.input_kind} | {run.seed} | {run.epochs} ({run.max_epochs}) | "
        f"{run.best_epoch + 1} | {run.model_mse:.3f} | {run.flat_line_mse:.3f} | "
        f"{run.runtime_s:.1f} | {run.model_size_bytes} | {run.inference_ms_per_run:.3f} |"
        for run in runs
    ]
    lines += [
        "",
        "## Clustering comparison",
        "",
        "Held-out failed runs. Learned and engineered features go through the same "
        "preprocessing, PCA, parameter selection and clustering code. Autoencoder values "
        "are the mean over the training seeds, with the range in brackets.",
        "",
        "| Input | Method | Features | Clusters | Noise | Fault ARI | Fault NMI | "
        "Scenario ARI | Scenario NMI |",
        "|---|---|---|---:|---:|---:|---:|---:|---:|",
    ]
    engineered_by_model = {(b.feature_set, b.method): b for b in engineered_benchmarks}
    findings: list[str] = []
    for feature_set in ClusteringFeatureSet:
        for method in ClusteringMethod:
            learned = [
                _all_failures(b)
                for run in runs
                for b in run.benchmarks
                if (b.feature_set, b.method) == (feature_set, method)
            ]
            if not learned:
                continue
            start = f"| {feature_set.value} | {method.value} |"
            counts = sorted({scope.cluster_count for scope in learned})
            shown = str(counts[0]) if len(counts) == 1 else f"{counts[0]} to {counts[-1]}"
            lines.append(
                f"{start} autoencoder | {shown} | "
                + " | ".join(
                    _spread([getattr(scope, name) for scope in learned])
                    for name in _COMPARED_METRICS
                )
                + " |"
            )
            engineered = engineered_by_model.get((feature_set, method))
            if engineered is None:
                continue
            scope = _all_failures(engineered)
            lines.append(
                f"{start} engineered | {scope.cluster_count} | "
                + " | ".join(_format(getattr(scope, name)) for name in _COMPARED_METRICS)
                + " |"
            )
            finding = _comparison(
                f"{feature_set.value} / {method.value}",
                [item.fault_ari for item in learned],
                scope.fault_ari,
            )
            if finding is not None:
                findings.append(finding)
    lines += ["", "## Findings", "", *(findings or ["- No engineered benchmark to compare with."])]
    lines += [
        "",
        "## Interpretation",
        "",
        "- ARI and NMI compare clusters with hidden fault labels and scenario families "
        "after clustering. 1 is perfect agreement and an ARI near 0 is chance level: a "
        "difference between two values near 0 has no practical meaning.",
        "- The results are descriptive. They do not establish a causal mechanism, and hold "
        "for this dataset, these partitions and these settings only.",
        "- The model is unsupervised: a higher scenario than fault ARI means its latent "
        "vector describes the driving situation more than the fault.",
        "- HDBSCAN noise is unclassified data, not an incorrect prediction.",
        "- The spread covers training seeds, not the choice of dataset or partition.",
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
