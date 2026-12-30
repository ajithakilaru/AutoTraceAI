"""Optional PyTorch telemetry autoencoder and learned-embedding clustering.

This module imports PyTorch only when it is loaded. The main application and CLI
remain runnable without the optional ``cpu`` extra because the CLI imports this
module only inside the ``autoencoder`` command.

The autoencoder trains on development and validation telemetry, never the held-out
evaluation partition. It learns a 24-dimensional latent representation by default
from event-aligned, fixed-length public or simulator-assisted sequences.

This module is blind: it opens the public half of a store only. Simulator-assisted
sequences come from true kinematics, so the caller has to pass in a loader for them
(:func:`autotrace_ai.ml.assisted.assisted_sequence_loader`).
"""

from collections.abc import Callable
from dataclasses import asdict, dataclass, field
from enum import StrEnum
from importlib.metadata import version
from pathlib import Path
from typing import Any, Final, cast

import numpy as np
import numpy.typing as npt
import pandas as pd
import torch
from sklearn.cluster import HDBSCAN, KMeans
from sklearn.decomposition import PCA
from sklearn.metrics import silhouette_score
from torch import Tensor, nn
from torch.utils.data import DataLoader, Dataset

from autotrace_ai import __version__
from autotrace_ai.ml.events import WINDOW_CHANNELS, anchor_event, event_window, window_grid
from autotrace_ai.ml.signals import BoolArray, FloatArray, load_signals
from autotrace_ai.schemas.clustering import (
    ClusteringConfig,
    ClusteringFeatureSet,
    ClusteringMethod,
    ClusteringModelMetadata,
    ClusterProfile,
)
from autotrace_ai.schemas.safety import Verdict
from autotrace_ai.storage.layout import StoreLayout
from autotrace_ai.storage.public import PublicStore

LIBRARIES: Final = ("numpy", "pandas", "scikit-learn", "torch", "pyarrow")
"""Libraries whose versions are stored with an autoencoder checkpoint."""

SequenceLoader = Callable[[str, float], tuple[FloatArray, BoolArray]]
"""Maps a run ID and its anchor time to ``(steps, channels)`` values and a presence mask."""


class SequenceInputKind(StrEnum):
    """Which telemetry channels an autoencoder reads."""

    RESTRICTED = "restricted"
    ASSISTED = "assisted"


@dataclass(frozen=True)
class SequenceConfig:
    """Fixed sequence dimensions and training settings."""

    input_kind: SequenceInputKind = SequenceInputKind.RESTRICTED
    before_s: float = 2.0
    after_s: float = 6.0
    period_s: float = 0.1
    latent_dim: int = 24
    hidden_channels: tuple[int, ...] = (16, 32)
    kernel_size: int = 3
    batch_size: int = 64
    learning_rate: float = 1e-3
    max_epochs: int = 50
    patience: int = 8
    seed: int = 0

    def __post_init__(self) -> None:
        if self.before_s < 0.0 or self.after_s < 0.0 or self.period_s <= 0.0:
            raise ValueError("window lengths must be non-negative and period_s positive")
        if self.latent_dim < 1 or self.batch_size < 1 or self.max_epochs < 1:
            raise ValueError("latent_dim, batch_size and max_epochs must be positive")
        if (
            self.patience < 1
            or self.learning_rate <= 0.0
            or self.kernel_size < 1
            or self.kernel_size % 2 == 0
        ):
            raise ValueError("patience, learning_rate and kernel_size are invalid")
        if len(self.hidden_channels) != 2 or any(value < 1 for value in self.hidden_channels):
            raise ValueError("hidden_channels needs two positive values")

    @property
    def input_length(self) -> int:
        """Number of fixed event-aligned time steps."""
        return len(window_grid(self.period_s, self.before_s, self.after_s))

    @property
    def channels(self) -> tuple[str, ...]:
        """Channel names for the selected input kind."""
        if self.input_kind is SequenceInputKind.RESTRICTED:
            return WINDOW_CHANNELS
        return (
            "true_ego_speed_mps",
            "true_ego_acceleration_mps2",
            "true_distance_m",
            "true_relative_velocity_mps",
            "target_acceleration_mps2",
            "requested_acceleration_mps2",
        )

    def to_dict(self) -> dict[str, Any]:
        """Return a JSON-serializable configuration."""
        return {
            "input_kind": self.input_kind.value,
            "before_s": self.before_s,
            "after_s": self.after_s,
            "period_s": self.period_s,
            "latent_dim": self.latent_dim,
            "hidden_channels": list(self.hidden_channels),
            "kernel_size": self.kernel_size,
            "batch_size": self.batch_size,
            "learning_rate": self.learning_rate,
            "max_epochs": self.max_epochs,
            "patience": self.patience,
            "seed": self.seed,
        }

    @classmethod
    def from_dict(cls, value: dict[str, Any]) -> "SequenceConfig":
        """Rebuild a configuration from JSON."""
        return cls(
            input_kind=SequenceInputKind(str(value["input_kind"])),
            before_s=float(value["before_s"]),
            after_s=float(value["after_s"]),
            period_s=float(value["period_s"]),
            latent_dim=int(value["latent_dim"]),
            hidden_channels=tuple(int(item) for item in value["hidden_channels"]),
            kernel_size=int(value["kernel_size"]),
            batch_size=int(value["batch_size"]),
            learning_rate=float(value["learning_rate"]),
            max_epochs=int(value["max_epochs"]),
            patience=int(value["patience"]),
            seed=int(value["seed"]),
        )


@dataclass(frozen=True)
class SequenceNormalizer:
    """Development-fitted channel means and standard deviations."""

    mean: npt.NDArray[np.float64]
    std: npt.NDArray[np.float64]

    @classmethod
    def fit(cls, values: Tensor, mask: Tensor) -> "SequenceNormalizer":
        """Fit on valid development samples only."""
        array = values.detach().cpu().numpy()
        valid = mask.detach().cpu().numpy().astype(bool)
        means = np.zeros(array.shape[-1], dtype=np.float64)
        stds = np.ones(array.shape[-1], dtype=np.float64)
        for channel in range(array.shape[-1]):
            selected = array[:, :, channel][valid[:, :, channel]]
            if selected.size:
                means[channel] = float(selected.mean())
                scale = float(selected.std())
                stds[channel] = scale if scale > 1e-12 else 1.0
        return cls(means, stds)

    def normalize(self, values: Tensor) -> Tensor:
        """Normalize valid values; invalid values remain zero."""
        mean = torch.as_tensor(self.mean, dtype=values.dtype, device=values.device)
        std = torch.as_tensor(self.std, dtype=values.dtype, device=values.device)
        return (values - mean) / std


@dataclass(frozen=True)
class SequenceData:
    """Fixed-length event-aligned telemetry tensors."""

    run_ids: tuple[str, ...]
    partitions: tuple[str, ...]
    values: Tensor
    mask: Tensor
    normalizer: SequenceNormalizer
    config: SequenceConfig

    def __len__(self) -> int:
        return len(self.run_ids)


@dataclass(frozen=True)
class TrainingHistory:
    """Epoch-by-epoch training and validation loss."""

    train_loss: tuple[float, ...] = field(default_factory=tuple)
    validation_loss: tuple[float, ...] = field(default_factory=tuple)
    best_epoch: int = 0


@dataclass(frozen=True)
class AutoencoderMetadata:
    """Training runtime, checkpoint size and CPU inference performance."""

    dataset: str
    input_kind: SequenceInputKind
    config: SequenceConfig
    training_run_ids: tuple[str, ...]
    validation_run_ids: tuple[str, ...]
    evaluation_run_ids: tuple[str, ...]
    runtime_s: float
    model_size_bytes: int
    inference_ms_per_run: float
    software_versions: dict[str, str]


@dataclass(frozen=True)
class EmbeddingAssignment:
    """One failed run's learned-embedding cluster assignment."""

    run_id: str
    cluster_id: int
    noise: bool
    latent_x: float
    latent_y: float


@dataclass(frozen=True)
class EmbeddingClusteringResult:
    """K-Means or HDBSCAN assignments over learned latent embeddings."""

    metadata: ClusteringModelMetadata
    assignments: tuple[EmbeddingAssignment, ...]
    profiles: tuple[ClusterProfile, ...]


class SequenceDataset(Dataset[tuple[Tensor, Tensor]]):
    """Tensor dataset for a sequence autoencoder."""

    def __init__(self, values: Tensor, mask: Tensor) -> None:
        self.values = values
        self.mask = mask

    def __len__(self) -> int:
        return len(self.values)

    def __getitem__(self, index: int) -> tuple[Tensor, Tensor]:
        return self.values[index], self.mask[index]


class ConvAutoencoder(nn.Module):
    """Lightweight 1D convolutional autoencoder."""

    def __init__(self, config: SequenceConfig) -> None:
        super().__init__()
        channels = len(config.channels)
        first, second = config.hidden_channels
        padding = config.kernel_size // 2
        self.config = config
        self.encoder = nn.Sequential(
            nn.Conv1d(channels, first, config.kernel_size, padding=padding),
            nn.ReLU(),
            nn.Conv1d(first, second, config.kernel_size, padding=padding),
            nn.ReLU(),
            nn.AdaptiveAvgPool1d(1),
        )
        self.to_latent = nn.Linear(second, config.latent_dim)
        self.from_latent = nn.Linear(config.latent_dim, second)
        self.decoder = nn.Sequential(
            nn.ConvTranspose1d(second, first, config.kernel_size, padding=padding),
            nn.ReLU(),
            nn.ConvTranspose1d(first, channels, config.kernel_size, padding=padding),
        )

    def encode(self, values: Tensor) -> Tensor:
        """Return a latent vector for each sequence."""
        encoded = cast(Tensor, self.encoder(values.transpose(1, 2))).squeeze(-1)
        return cast(Tensor, self.to_latent(encoded))

    def forward(self, values: Tensor) -> Tensor:
        """Reconstruct a sequence with the same shape as ``values``."""
        latent = self.encode(values)
        decoded = self.from_latent(latent).unsqueeze(-1)
        decoded = decoded.expand(-1, -1, values.shape[1])
        return cast(Tensor, self.decoder(decoded).transpose(1, 2))


def masked_mse_loss(reconstruction: Tensor, values: Tensor, mask: Tensor) -> Tensor:
    """Mean squared error over valid samples only."""
    valid = mask.to(dtype=reconstruction.dtype)
    denominator = valid.sum().clamp_min(1.0)
    return ((reconstruction - values).square() * valid).sum() / denominator


def _software_versions() -> dict[str, str]:
    return {"autotrace-ai": __version__, **{name: version(name) for name in LIBRARIES}}


def restricted_sequence_loader(public: PublicStore, config: SequenceConfig) -> SequenceLoader:
    """Return a loader of controller-accessible sequences from the public store."""

    def load(run_id: str, anchor_time_s: float) -> tuple[FloatArray, BoolArray]:
        window = event_window(
            load_signals(public, run_id),
            anchor_time_s,
            config.period_s,
            before_s=config.before_s,
            after_s=config.after_s,
        )
        values = np.stack([window.channels[name] for name in config.channels], axis=1)
        return values, window.present

    return load


def prepare_sequences(
    root: Path,
    dataset: str,
    input_kind: SequenceInputKind,
    config: SequenceConfig | None = None,
    *,
    assisted_loader: SequenceLoader | None = None,
) -> SequenceData:
    """Prepare fixed event-aligned sequences with development-fitted normalization.

    Args:
        root: Experiment store directory.
        dataset: Dataset name.
        input_kind: Which telemetry channels to read.
        config: Sequence settings; defaults to those of ``input_kind``.
        assisted_loader: Source of simulator-assisted sequences. Required for assisted
            input, and rejected for restricted input.

    Raises:
        ValueError: If the arguments do not match or no run has a usable sequence.
    """
    config = config or SequenceConfig(input_kind=input_kind)
    if config.input_kind is not input_kind:
        raise ValueError("config input_kind does not match input_kind")
    if (assisted_loader is not None) != (input_kind is SequenceInputKind.ASSISTED):
        raise ValueError("assisted_loader must be given for assisted input only")
    run_ids: list[str] = []
    partitions: list[str] = []
    values: list[npt.NDArray[np.float64]] = []
    masks: list[npt.NDArray[np.bool_]] = []
    with PublicStore(root, read_only=True) as public:
        load = assisted_loader or restricted_sequence_loader(public, config)
        memberships = public.dataset_runs(dataset)
        scenarios: dict[str, Any] = {}
        for run_id, _, partition in memberships:
            row = public.run_row(run_id)
            if row["telemetry_path"] is None:
                continue
            scenario_hash = str(row["scenario_hash"])
            if scenario_hash not in scenarios:
                scenarios[scenario_hash] = public.load_scenario(scenario_hash)
            anchor = anchor_event(scenarios[scenario_hash])
            if anchor is None:
                continue
            sequence, present = load(run_id, anchor.time_s)
            mask_array = present[:, None] & np.isfinite(sequence)
            sequence = np.where(mask_array, sequence, 0.0)
            run_ids.append(run_id)
            partitions.append(partition.value)
            values.append(sequence)
            masks.append(mask_array)
    if not run_ids:
        raise ValueError("the dataset has no usable telemetry sequences")
    raw = torch.as_tensor(np.stack(values), dtype=torch.float32)
    mask_tensor = torch.as_tensor(np.stack(masks), dtype=torch.bool)
    dev = torch.tensor([partition == "development" for partition in partitions], dtype=torch.bool)
    normalizer = SequenceNormalizer.fit(raw[dev], mask_tensor[dev])
    normalized = normalizer.normalize(raw)
    normalized = torch.where(mask_tensor, normalized, torch.zeros_like(normalized))
    return SequenceData(
        run_ids=tuple(run_ids),
        partitions=tuple(partitions),
        values=normalized,
        mask=mask_tensor,
        normalizer=normalizer,
        config=config,
    )


def _partition_indices(data: SequenceData, partition: str) -> list[int]:
    return [index for index, name in enumerate(data.partitions) if name == partition]


def train_autoencoder(
    data: SequenceData,
    checkpoint_path: Path,
    *,
    dataset: str,
) -> tuple[ConvAutoencoder, TrainingHistory, AutoencoderMetadata]:
    """Train with development rows, validate on validation rows, and early stop."""
    torch.manual_seed(data.config.seed)
    np.random.seed(data.config.seed)
    torch.use_deterministic_algorithms(True)
    dev = _partition_indices(data, "development")
    validation = _partition_indices(data, "validation")
    evaluation = _partition_indices(data, "evaluation")
    if not dev or not validation or not evaluation:
        raise ValueError("development, validation and evaluation rows are required")
    model = ConvAutoencoder(data.config)
    optimizer = torch.optim.Adam(model.parameters(), lr=data.config.learning_rate)
    train_loader = DataLoader(
        SequenceDataset(data.values[dev], data.mask[dev]),
        batch_size=data.config.batch_size,
        shuffle=True,
        generator=torch.Generator().manual_seed(data.config.seed),
    )
    validation_loader = DataLoader(
        SequenceDataset(data.values[validation], data.mask[validation]),
        batch_size=data.config.batch_size,
        shuffle=False,
    )
    train_loss: list[float] = []
    validation_loss: list[float] = []
    best_state: dict[str, Tensor] | None = None
    best_validation = float("inf")
    best_epoch = 0
    waited = 0
    started = __import__("time").perf_counter()
    for epoch in range(data.config.max_epochs):
        model.train()
        losses: list[float] = []
        for values, mask in train_loader:
            optimizer.zero_grad(set_to_none=True)
            reconstruction = model(values)
            loss = masked_mse_loss(reconstruction, values, mask)
            loss.backward()  # type: ignore[no-untyped-call]
            optimizer.step()
            losses.append(float(loss.detach()))
        train_loss.append(float(np.mean(losses)))
        model.eval()
        losses = []
        with torch.inference_mode():
            for values, mask in validation_loader:
                reconstruction = model(values)
                losses.append(float(masked_mse_loss(reconstruction, values, mask)))
        current = float(np.mean(losses))
        validation_loss.append(current)
        if current < best_validation:
            best_validation = current
            best_epoch = epoch
            best_state = {
                name: value.detach().clone() for name, value in model.state_dict().items()
            }
            waited = 0
        else:
            waited += 1
            if waited >= data.config.patience:
                break
    if best_state is None:
        raise RuntimeError("training produced no checkpoint")
    model.load_state_dict(best_state)
    runtime_s = __import__("time").perf_counter() - started
    model_size_bytes = sum(
        parameter.numel() * parameter.element_size() for parameter in model.parameters()
    )
    sample = data.values[evaluation[: min(100, len(evaluation))]]
    inference_started = __import__("time").perf_counter()
    with torch.inference_mode():
        for index in range(0, len(sample), data.config.batch_size):
            model(sample[index : index + data.config.batch_size])
    inference_ms_per_run = (
        (__import__("time").perf_counter() - inference_started) * 1000.0 / len(sample)
    )
    history = TrainingHistory(
        train_loss=tuple(train_loss),
        validation_loss=tuple(validation_loss),
        best_epoch=best_epoch,
    )
    metadata = AutoencoderMetadata(
        dataset=dataset,
        input_kind=data.config.input_kind,
        config=data.config,
        training_run_ids=tuple(data.run_ids[index] for index in dev),
        validation_run_ids=tuple(data.run_ids[index] for index in validation),
        evaluation_run_ids=tuple(data.run_ids[index] for index in evaluation),
        runtime_s=runtime_s,
        model_size_bytes=model_size_bytes,
        inference_ms_per_run=inference_ms_per_run,
        software_versions=_software_versions(),
    )
    checkpoint_path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "model_state": best_state,
            "optimizer_state": optimizer.state_dict(),
            "config": data.config.to_dict(),
            "normalizer": {
                "mean": data.normalizer.mean,
                "std": data.normalizer.std,
            },
            "history": {
                "train_loss": history.train_loss,
                "validation_loss": history.validation_loss,
                "best_epoch": history.best_epoch,
            },
            "metadata": {
                "dataset": metadata.dataset,
                "input_kind": metadata.input_kind.value,
                "training_run_ids": metadata.training_run_ids,
                "validation_run_ids": metadata.validation_run_ids,
                "evaluation_run_ids": metadata.evaluation_run_ids,
                "runtime_s": metadata.runtime_s,
                "model_size_bytes": metadata.model_size_bytes,
                "inference_ms_per_run": metadata.inference_ms_per_run,
                "software_versions": metadata.software_versions,
            },
        },
        checkpoint_path,
    )
    return model, history, metadata


def load_checkpoint(
    checkpoint_path: Path,
) -> tuple[
    ConvAutoencoder, SequenceConfig, SequenceNormalizer, TrainingHistory, AutoencoderMetadata
]:
    """Load a saved autoencoder checkpoint."""
    checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
    config = SequenceConfig.from_dict(checkpoint["config"])
    model = ConvAutoencoder(config)
    model.load_state_dict(checkpoint["model_state"])
    normalizer = SequenceNormalizer(
        np.array(checkpoint["normalizer"]["mean"], dtype=np.float64),
        np.array(checkpoint["normalizer"]["std"], dtype=np.float64),
    )
    history_data = checkpoint["history"]
    history = TrainingHistory(
        train_loss=tuple(float(value) for value in history_data["train_loss"]),
        validation_loss=tuple(float(value) for value in history_data["validation_loss"]),
        best_epoch=int(history_data["best_epoch"]),
    )
    metadata_data = checkpoint["metadata"]
    metadata = AutoencoderMetadata(
        dataset=str(metadata_data["dataset"]),
        input_kind=SequenceInputKind(str(metadata_data["input_kind"])),
        config=config,
        training_run_ids=tuple(str(value) for value in metadata_data["training_run_ids"]),
        validation_run_ids=tuple(str(value) for value in metadata_data["validation_run_ids"]),
        evaluation_run_ids=tuple(str(value) for value in metadata_data["evaluation_run_ids"]),
        runtime_s=float(metadata_data["runtime_s"]),
        model_size_bytes=int(metadata_data["model_size_bytes"]),
        inference_ms_per_run=float(metadata_data["inference_ms_per_run"]),
        software_versions=dict(metadata_data["software_versions"]),
    )
    return model, config, normalizer, history, metadata


def extract_embeddings(
    data: SequenceData,
    model: ConvAutoencoder,
) -> pd.DataFrame:
    """Encode every telemetry sequence into its latent vector."""
    model.eval()
    embeddings: list[npt.NDArray[np.float64]] = []
    loader = DataLoader(
        SequenceDataset(data.values, data.mask),
        batch_size=data.config.batch_size,
        shuffle=False,
    )
    with torch.inference_mode():
        for values, _ in loader:
            embeddings.append(model.encode(values).cpu().numpy())
    latent = np.vstack(embeddings)
    columns = [f"latent_{index:02d}" for index in range(data.config.latent_dim)]
    table = pd.DataFrame(latent, index=data.run_ids, columns=columns)
    table.insert(0, "partition", data.partitions)
    return table


def write_training_loss(history: TrainingHistory, path: Path) -> None:
    """Write training and validation loss curves."""
    import matplotlib

    matplotlib.use("Agg")
    from matplotlib import pyplot as plt

    figure, axis = plt.subplots(figsize=(7, 4))
    axis.plot(history.train_loss, label="training")
    axis.plot(history.validation_loss, label="validation")
    axis.set_xlabel("Epoch")
    axis.set_ylabel("Masked reconstruction loss")
    axis.legend()
    path.parent.mkdir(parents=True, exist_ok=True)
    figure.tight_layout()
    figure.savefig(path, dpi=160)
    plt.close(figure)


def write_reconstruction_plot(
    data: SequenceData,
    model: ConvAutoencoder,
    run_id: str,
    path: Path,
) -> None:
    """Write input-versus-reconstruction signals for one representative run."""
    import matplotlib

    matplotlib.use("Agg")
    from matplotlib import pyplot as plt

    index = data.run_ids.index(run_id)
    values = data.values[index : index + 1]
    mask = data.mask[index : index + 1]
    model.eval()
    with torch.inference_mode():
        reconstruction = model(values)
    mean = torch.as_tensor(data.normalizer.mean, dtype=values.dtype)
    std = torch.as_tensor(data.normalizer.std, dtype=values.dtype)
    input_values = (values * std + mean).cpu().numpy()[0]
    reconstructed = (reconstruction * std + mean).cpu().numpy()[0]
    valid = mask.cpu().numpy()[0]
    times = np.arange(data.config.input_length) * data.config.period_s
    figure, axes = plt.subplots(len(data.config.channels), 1, figsize=(9, 12), sharex=True)
    for channel, (axis, name) in enumerate(zip(axes, data.config.channels, strict=True)):
        observed = np.where(valid[:, channel], input_values[:, channel], np.nan)
        predicted = np.where(valid[:, channel], reconstructed[:, channel], np.nan)
        axis.plot(times, observed, label="input", linewidth=1.5)
        axis.plot(times, predicted, label="reconstruction", linewidth=1.5)
        axis.set_ylabel(name)
        axis.grid(alpha=0.2)
    axes[0].legend()
    axes[-1].set_xlabel("Time from anchor (s)")
    path.parent.mkdir(parents=True, exist_ok=True)
    figure.tight_layout()
    figure.savefig(path, dpi=160)
    plt.close(figure)


def write_embedding_scatter(result: EmbeddingClusteringResult, path: Path) -> None:
    """Write a latent PCA scatter plot of learned-embedding assignments."""
    import matplotlib

    matplotlib.use("Agg")
    from matplotlib import pyplot as plt

    figure, axis = plt.subplots(figsize=(7, 5))
    for cluster_id in sorted({assignment.cluster_id for assignment in result.assignments}):
        selected = [
            assignment for assignment in result.assignments if assignment.cluster_id == cluster_id
        ]
        axis.scatter(
            [assignment.latent_x for assignment in selected],
            [assignment.latent_y for assignment in selected],
            label="noise" if cluster_id == -1 else f"cluster {cluster_id}",
            color="#9aa0a6" if cluster_id == -1 else None,
            alpha=0.85,
        )
    axis.set_xlabel("Latent PCA 1")
    axis.set_ylabel("Latent PCA 2")
    axis.legend()
    path.parent.mkdir(parents=True, exist_ok=True)
    figure.tight_layout()
    figure.savefig(path, dpi=160)
    plt.close(figure)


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
    return float(silhouette_score(values[non_noise], selected)), float(np.mean(~non_noise))


def _failed_run_ids(root: Path, dataset: str, embeddings: pd.DataFrame) -> tuple[str, ...]:
    with PublicStore(root, read_only=True) as public:
        failed = [
            run_id
            for run_id in embeddings.index
            if Verdict(public.run_row(str(run_id))["verdict"]) is Verdict.FAIL
        ]
    return tuple(sorted(failed))


def _profiles(
    embeddings: pd.DataFrame,
    run_ids: tuple[str, ...],
    labels: npt.NDArray[np.int64],
    pca_values: npt.NDArray[np.float64],
) -> tuple[ClusterProfile, ...]:
    latent_columns = [column for column in embeddings.columns if column.startswith("latent_")]
    profiles: list[ClusterProfile] = []
    for cluster_id in sorted(np.unique(labels)):
        selected = labels == cluster_id
        selected_ids = tuple(run_id for run_id, keep in zip(run_ids, selected, strict=True) if keep)
        centroid = pca_values[selected].mean(axis=0)
        distances = np.linalg.norm(pca_values[selected] - centroid, axis=1)
        representative = selected_ids[int(np.argmin(distances))]
        means = embeddings.loc[list(selected_ids), latent_columns].mean(axis=0)
        profiles.append(
            ClusterProfile(
                cluster_id=int(cluster_id),
                run_count=len(selected_ids),
                noise=bool(cluster_id == -1),
                representative_run_id=representative,
                feature_mean={name: float(value) for name, value in means.items()},
            )
        )
    return tuple(profiles)


def cluster_embeddings(
    root: Path,
    dataset: str,
    input_kind: SequenceInputKind,
    method: ClusteringMethod,
    embeddings: pd.DataFrame,
    config: ClusteringConfig | None = None,
) -> EmbeddingClusteringResult:
    """Cluster failed learned embeddings with K-Means or HDBSCAN."""
    config = config or ClusteringConfig()
    failed = _failed_run_ids(root, dataset, embeddings)
    failed_table = embeddings.loc[list(failed)]
    dev = failed_table[failed_table["partition"] == "development"]
    validation = failed_table[failed_table["partition"] == "validation"]
    evaluation = failed_table[failed_table["partition"] == "evaluation"]
    if len(dev) < 2 or len(validation) < 2 or len(evaluation) < 2:
        raise ValueError("at least two failed runs are required in every partition")
    latent_columns = [column for column in embeddings.columns if column.startswith("latent_")]
    dev_values = dev[latent_columns].to_numpy(dtype=float)
    validation_values = validation[latent_columns].to_numpy(dtype=float)
    evaluation_values = evaluation[latent_columns].to_numpy(dtype=float)
    selected_parameters: dict[str, int | float | str | None] = {}
    if method is ClusteringMethod.KMEANS:
        best: tuple[float, int] | None = None
        for k in config.kmeans_k:
            if k < 2 or k >= len(validation_values):
                continue
            model = KMeans(n_clusters=k, n_init=20, random_state=config.random_seed)
            model.fit(dev_values)
            labels = model.predict(validation_values)
            score = _silhouette(labels, validation_values)
            candidate = (score, k)
            if best is None or candidate > best:
                best = candidate
        if best is None:
            raise ValueError("no valid K-Means parameter candidate")
        k = best[1]
        model = KMeans(n_clusters=k, n_init=20, random_state=config.random_seed)
        model.fit(dev_values)
        labels = model.predict(evaluation_values).astype(np.int64)
        run_ids = tuple(str(run_id) for run_id in evaluation.index)
        fitted_ids = tuple(str(run_id) for run_id in dev.index)
        selected_parameters.update({"k": k, "latent_dim": len(latent_columns)})
    else:
        best_hdbscan: tuple[float, int, int | None] | None = None
        combined = np.vstack((dev_values, validation_values))
        for min_cluster_size in config.hdbscan_min_cluster_size:
            if min_cluster_size < 2 or min_cluster_size > len(combined):
                continue
            for min_samples in config.hdbscan_min_samples:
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
                hdbscan_candidate = (score, -min_cluster_size, min_samples)
                if best_hdbscan is None or hdbscan_candidate[:2] > best_hdbscan[:2]:
                    best_hdbscan = hdbscan_candidate
        if best_hdbscan is None:
            raise ValueError("no valid HDBSCAN parameter candidate")
        min_cluster_size = -best_hdbscan[1]
        min_samples = best_hdbscan[2]
        combined = np.vstack((dev_values, validation_values, evaluation_values))
        model = HDBSCAN(
            min_cluster_size=min_cluster_size,
            min_samples=min_samples,
            metric="euclidean",
            cluster_selection_method="eom",
            copy=False,
        )
        labels = model.fit_predict(combined).astype(np.int64)
        run_ids = tuple(
            str(run_id) for run_id in (*dev.index, *validation.index, *evaluation.index)
        )
        fitted_ids = run_ids
        selected_parameters.clear()
        selected_parameters.update(
            {
                "min_cluster_size": min_cluster_size,
                "min_samples": min_samples,
                "latent_dim": len(latent_columns),
            }
        )
    pca = PCA(n_components=2, svd_solver="full")
    pca_values = pca.fit_transform(
        embeddings.loc[list(run_ids), latent_columns].to_numpy(dtype=float)
    )
    assignments = tuple(
        EmbeddingAssignment(
            run_id=run_id,
            cluster_id=int(cluster_id),
            noise=bool(cluster_id == -1),
            latent_x=float(pca_values[index, 0]),
            latent_y=float(pca_values[index, 1]),
        )
        for index, (run_id, cluster_id) in enumerate(zip(run_ids, labels, strict=True))
    )
    feature_set = (
        ClusteringFeatureSet.RESTRICTED
        if input_kind is SequenceInputKind.RESTRICTED
        else ClusteringFeatureSet.ASSISTED
    )
    metadata = ClusteringModelMetadata(
        dataset=dataset,
        feature_set=feature_set,
        method=method,
        config=config,
        selected_parameters=selected_parameters,
        preprocessing_fitted_run_ids=tuple(str(run_id) for run_id in dev.index),
        fitted_run_ids=fitted_ids,
        evaluation_run_ids=tuple(str(run_id) for run_id in evaluation.index),
        explained_variance_ratio=tuple(float(value) for value in pca.explained_variance_ratio_),
        software_versions=_software_versions(),
    )
    return EmbeddingClusteringResult(
        metadata=metadata,
        assignments=assignments,
        profiles=_profiles(embeddings, run_ids, labels, pca_values),
    )


def embedding_result_path(
    root: Path,
    dataset: str,
    input_kind: SequenceInputKind,
    method: ClusteringMethod,
) -> Path:
    """Return the JSON path for a learned-embedding clustering result."""
    half = (
        StoreLayout(root).public_dir
        if input_kind is SequenceInputKind.RESTRICTED
        else StoreLayout(root).private_dir
    )
    return half / "autoencoder" / dataset / f"{input_kind.value}-{method.value}.json"


def write_embedding_result(
    root: Path,
    dataset: str,
    input_kind: SequenceInputKind,
    method: ClusteringMethod,
    result: EmbeddingClusteringResult,
) -> Path:
    """Write a learned-embedding clustering result atomically."""
    path = embedding_result_path(root, dataset, input_kind, method)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + ".tmp")
    payload = {
        "metadata": result.metadata.model_dump(mode="json"),
        "assignments": [asdict(assignment) for assignment in result.assignments],
        "profiles": [profile.model_dump(mode="json") for profile in result.profiles],
    }
    temporary.write_text(
        __import__("json").dumps(payload, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    temporary.replace(path)
    return path
