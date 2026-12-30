"""Tests for the optional PyTorch telemetry autoencoder."""

import shutil
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq
import pytest

torch = pytest.importorskip("torch", reason="needs the optional cpu extra")

from autotrace_ai.ml.assisted import (  # noqa: E402
    EXCLUDED_COLUMNS,
    SEQUENCE_COLUMNS,
    assisted_sequence_loader,
)
from autotrace_ai.ml.autoencoder import (  # noqa: E402
    ConvAutoencoder,
    SequenceConfig,
    SequenceData,
    SequenceInputKind,
    SequenceNormalizer,
    load_checkpoint,
    masked_mse_loss,
    prepare_sequences,
    train_autoencoder,
)
from autotrace_ai.ml.events import window_grid  # noqa: E402
from autotrace_ai.storage.layout import StoreLayout  # noqa: E402
from tests.conftest import REPO_ROOT  # noqa: E402

SAMPLE = REPO_ROOT / "datasets" / "sample"


def _sequence_data() -> SequenceData:
    rng = np.random.default_rng(7)
    config = SequenceConfig(
        input_kind=SequenceInputKind.RESTRICTED,
        latent_dim=8,
        hidden_channels=(8, 16),
        batch_size=4,
        max_epochs=2,
        patience=2,
        seed=7,
    )
    values = torch.as_tensor(rng.normal(size=(12, config.input_length, 6)), dtype=torch.float32)
    mask = torch.ones_like(values, dtype=torch.bool)
    normalizer = SequenceNormalizer(
        mean=np.zeros(6, dtype=np.float64),
        std=np.ones(6, dtype=np.float64),
    )
    partitions = ("development",) * 4 + ("validation",) * 4 + ("evaluation",) * 4
    return SequenceData(
        run_ids=tuple(f"r{index}" for index in range(12)),
        partitions=partitions,
        values=values,
        mask=mask,
        normalizer=normalizer,
        config=config,
    )


def test_autoencoder_input_output_dimensions() -> None:
    data = _sequence_data()
    model = ConvAutoencoder(data.config)
    values = data.values[:2]
    reconstruction = model(values)
    latent = model.encode(values)
    assert reconstruction.shape == values.shape
    assert latent.shape == (2, data.config.latent_dim)


def test_masked_mse_excludes_invalid_samples() -> None:
    values = torch.tensor([[[1.0], [2.0], [3.0]]])
    reconstruction = torch.tensor([[[2.0], [4.0], [1000.0]]])
    mask = torch.tensor([[[True], [True], [False]]])
    assert masked_mse_loss(reconstruction, values, mask).item() == pytest.approx(2.5)


def test_training_smoke_and_checkpoint_loading(tmp_path: Path) -> None:
    data = _sequence_data()
    checkpoint = tmp_path / "autoencoder.pt"
    model, history, metadata = train_autoencoder(data, checkpoint, dataset="toy")
    assert checkpoint.is_file()
    assert len(history.train_loss) >= 1
    assert len(history.validation_loss) >= 1
    assert metadata.model_size_bytes > 0
    assert metadata.inference_ms_per_run > 0.0
    loaded, config, normalizer, loaded_history, loaded_metadata = load_checkpoint(checkpoint)
    assert config == data.config
    assert normalizer.mean.shape == (6,)
    assert loaded_history == history
    assert loaded_metadata == metadata
    assert loaded(data.values[:1]).shape == data.values[:1].shape
    assert model(data.values[:1]).shape == data.values[:1].shape


def test_fixed_sequence_length() -> None:
    config = SequenceConfig(input_kind=SequenceInputKind.RESTRICTED)
    assert config.input_length == 81
    assert len(config.channels) == 6


def test_restricted_sequences_need_no_ground_truth(tmp_path: Path) -> None:
    shutil.copytree(SAMPLE / "public", tmp_path / "public")
    data = prepare_sequences(tmp_path, "sample_v1", SequenceInputKind.RESTRICTED)
    assert data.values.shape == (18, 81, 6)
    assert bool(data.mask.any())


def test_assisted_sequences_hold_the_true_columns_at_the_grid_times() -> None:
    config = SequenceConfig(input_kind=SequenceInputKind.ASSISTED)
    assert set(config.channels) == set(SEQUENCE_COLUMNS)
    assert not set(SEQUENCE_COLUMNS.values()) & set(EXCLUDED_COLUMNS)
    grid = window_grid(config.period_s, config.before_s, config.after_s)
    loader = assisted_sequence_loader(SAMPLE, config.channels, grid)
    data = prepare_sequences(
        SAMPLE, "sample_v1", SequenceInputKind.ASSISTED, config, assisted_loader=loader
    )
    assert data.values.shape == (18, 81, 6)

    run_id = data.run_ids[0]
    path = StoreLayout(SAMPLE).resolve(StoreLayout.private_telemetry(run_id))
    rows = pq.read_table(path, columns=["time_s", "ego_speed_mps"]).to_pydict()
    anchor_time_s = rows["time_s"][30]
    values, present = loader(run_id, anchor_time_s)
    zero = int(np.argmin(np.abs(grid)))
    assert present[zero]
    speed = config.channels.index("true_ego_speed_mps")
    assert values[zero, speed] == rows["ego_speed_mps"][30]
    # Steps after the end of the run are missing, not repeated.
    values, present = loader(run_id, rows["time_s"][-1])
    assert not present[zero + 1 :].any()
    assert np.isnan(values[zero + 1 :]).all()


def test_the_assisted_loader_must_match_the_input_kind() -> None:
    with pytest.raises(ValueError, match="assisted_loader"):
        prepare_sequences(SAMPLE, "sample_v1", SequenceInputKind.ASSISTED)
    loader = assisted_sequence_loader(SAMPLE, (), np.zeros(1))
    with pytest.raises(ValueError, match="assisted_loader"):
        prepare_sequences(SAMPLE, "sample_v1", SequenceInputKind.RESTRICTED, assisted_loader=loader)
