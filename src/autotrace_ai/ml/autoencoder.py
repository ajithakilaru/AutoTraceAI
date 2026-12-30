"""Optional PyTorch telemetry autoencoder and learned-embedding clustering.

This module imports PyTorch only when it is loaded. The main application and CLI
remain runnable without the optional ``cpu`` extra because the CLI imports this
module only inside the ``autoencoder`` command.

The weights are fitted on development telemetry. Validation telemetry only decides when
to stop, and the held-out evaluation partition is used by neither. The model learns a
24-dimensional latent representation by default from event-aligned, fixed-length public
or simulator-assisted sequences.

The latent vector is computed from every time position of the encoded sequence, so it
can represent *when* something happens. The learned embeddings have the layout of a
feature table: :func:`autotrace_ai.ml.clustering.cluster_dataset` clusters them exactly
as it clusters the engineered features.

This module is blind: it opens the public half of a store only. Simulator-assisted
sequences come from true kinematics, so the caller has to pass in a loader for them
(:func:`autotrace_ai.ml.assisted.assisted_sequence_loader`).
"""

import time
from collections.abc import Callable
from dataclasses import dataclass, field
from enum import StrEnum
from importlib.metadata import version
from pathlib import Path
from typing import Any, Final, cast

import numpy as np
import numpy.typing as npt
import pandas as pd
import torch
from torch import Tensor, nn
from torch.utils.data import DataLoader, Dataset

from autotrace_ai import __version__
from autotrace_ai.ml.events import WINDOW_CHANNELS, anchor_event, event_window, window_grid
from autotrace_ai.ml.signals import BoolArray, FloatArray, load_signals
from autotrace_ai.schemas.clustering import (
    ClusteringFeatureSet,
    ClusteringMethod,
    ClusteringResult,
)
from autotrace_ai.storage.layout import StoreLayout
from autotrace_ai.storage.public import PublicStore

LIBRARIES: Final = ("numpy", "pandas", "scikit-learn", "torch", "pyarrow")
"""Libraries whose versions are stored with an autoencoder checkpoint."""

SequenceLoader = Callable[[str, float], tuple[FloatArray, BoolArray]]
"""Maps a run ID and its anchor time to ``(steps, channels)`` values and a presence mask."""


ARCHITECTURE_VERSION: Final = 2
"""Changes with the network layout. Version 1 averaged over time before the latent vector
and could only reconstruct a constant signal."""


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
    max_epochs: int = 300
    patience: int = 20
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
    base_scenario_ids: tuple[str, ...]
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
    """Lightweight 1D convolutional autoencoder that keeps the time axis.

    Two strided convolutions shorten the sequence to about a quarter. All remaining time
    positions are flattened into the latent layer, and the decoder mirrors the encoder.
    """

    def __init__(self, config: SequenceConfig) -> None:
        super().__init__()
        channels = len(config.channels)
        first, second = config.hidden_channels
        kernel, padding = config.kernel_size, config.kernel_size // 2
        half = (config.input_length + 1) // 2
        quarter = (half + 1) // 2
        self.config = config
        self._encoded_shape = (second, quarter)
        self.encoder = nn.Sequential(
            nn.Conv1d(channels, first, kernel, stride=2, padding=padding),
            nn.ReLU(),
            nn.Conv1d(first, second, kernel, stride=2, padding=padding),
            nn.ReLU(),
            nn.Flatten(),
        )
        self.to_latent = nn.Linear(second * quarter, config.latent_dim)
        self.from_latent = nn.Linear(config.latent_dim, second * quarter)
        # A stride-2 transposed convolution gives an odd length; one more step of output
        # padding restores an even one.
        self.decoder = nn.Sequential(
            nn.ReLU(),
            nn.ConvTranspose1d(
                second, first, kernel, stride=2, padding=padding, output_padding=1 - half % 2
            ),
            nn.ReLU(),
            nn.ConvTranspose1d(
                first,
                channels,
                kernel,
                stride=2,
                padding=padding,
                output_padding=1 - config.input_length % 2,
            ),
        )

    def encode(self, values: Tensor) -> Tensor:
        """Return a latent vector for each sequence."""
        return cast(Tensor, self.to_latent(self.encoder(values.transpose(1, 2))))

    def forward(self, values: Tensor) -> Tensor:
        """Reconstruct a sequence with the same shape as ``values``."""
        decoded = self.from_latent(self.encode(values)).unflatten(1, self._encoded_shape)
        return cast(Tensor, self.decoder(decoded).transpose(1, 2))


def masked_mse_loss(reconstruction: Tensor, values: Tensor, mask: Tensor) -> Tensor:
    """Mean squared error over valid samples only."""
    valid = mask.to(dtype=reconstruction.dtype)
    denominator = valid.sum().clamp_min(1.0)
    return ((reconstruction - values).square() * valid).sum() / denominator


@dataclass(frozen=True)
class ReconstructionQuality:
    """Masked reconstruction error on held-out runs, in normalized units.

    Attributes:
        model_mse: Error of the autoencoder.
        flat_line_mse: Error of the best constant per run and channel. A model that is not
            clearly below it has learned nothing about how signals change over time.
    """

    model_mse: float
    flat_line_mse: float


def reconstruction_quality(data: SequenceData, model: ConvAutoencoder) -> ReconstructionQuality:
    """Measure a trained model on the evaluation partition. Never used for training."""
    rows = _partition_indices(data, "evaluation")
    values, mask = data.values[rows], data.mask[rows]
    weights = mask.to(values.dtype)
    mean = (values * weights).sum(1, keepdim=True) / weights.sum(1, keepdim=True).clamp_min(1.0)
    model.eval()
    with torch.inference_mode():
        reconstruction = model(values)
    return ReconstructionQuality(
        model_mse=float(masked_mse_loss(reconstruction, values, mask)),
        flat_line_mse=float(masked_mse_loss(mean.expand_as(values), values, mask)),
    )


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
    base_scenario_ids: list[str] = []
    partitions: list[str] = []
    values: list[npt.NDArray[np.float64]] = []
    masks: list[npt.NDArray[np.bool_]] = []
    with PublicStore(root, read_only=True) as public:
        load = assisted_loader or restricted_sequence_loader(public, config)
        memberships = public.dataset_runs(dataset)
        scenarios: dict[str, Any] = {}
        for run_id, base_scenario_id, partition in memberships:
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
            base_scenario_ids.append(base_scenario_id)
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
        base_scenario_ids=tuple(base_scenario_ids),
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
    started = time.perf_counter()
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
    runtime_s = time.perf_counter() - started
    model_size_bytes = sum(
        parameter.numel() * parameter.element_size() for parameter in model.parameters()
    )
    sample = data.values[evaluation[: min(100, len(evaluation))]]
    inference_started = time.perf_counter()
    with torch.inference_mode():
        for index in range(0, len(sample), data.config.batch_size):
            model(sample[index : index + data.config.batch_size])
    inference_ms_per_run = (time.perf_counter() - inference_started) * 1000.0 / len(sample)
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
            "architecture_version": ARCHITECTURE_VERSION,
            "model_state": best_state,
            "optimizer_state": optimizer.state_dict(),
            "config": data.config.to_dict(),
            "normalizer": {
                "mean": data.normalizer.mean.tolist(),
                "std": data.normalizer.std.tolist(),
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
    """Load a saved autoencoder checkpoint, without executing any pickled code.

    Raises:
        ValueError: If the checkpoint holds another network layout.
    """
    checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=True)
    found = checkpoint.get("architecture_version", 1)
    if found != ARCHITECTURE_VERSION:
        raise ValueError(
            f"{checkpoint_path} has architecture version {found}, expected "
            f"{ARCHITECTURE_VERSION}; train the autoencoder again"
        )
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
    """Encode every telemetry sequence into its latent vector.

    Returns:
        One row per run with the layout of a feature table: the base scenario and the
        partition, then the latent values.
    """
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
    table.insert(0, "base_scenario_id", data.base_scenario_ids)
    table.insert(1, "partition", data.partitions)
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
    times = window_grid(data.config.period_s, data.config.before_s, data.config.after_s)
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


def clustering_feature_set(input_kind: SequenceInputKind) -> ClusteringFeatureSet:
    """Return the engineered feature set that reads the same tier of data."""
    return ClusteringFeatureSet(input_kind.value)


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
    result: ClusteringResult,
) -> Path:
    """Write a learned-embedding clustering result atomically."""
    path = embedding_result_path(root, dataset, input_kind, method)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + ".tmp")
    temporary.write_text(result.model_dump_json(indent=2) + "\n", encoding="utf-8")
    temporary.replace(path)
    return path
