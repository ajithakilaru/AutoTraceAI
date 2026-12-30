"""Tests for the optional PyTorch telemetry autoencoder."""

import shutil
from dataclasses import replace
from pathlib import Path

import numpy as np
import pandas as pd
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
    extract_embeddings,
    load_checkpoint,
    masked_mse_loss,
    prepare_sequences,
    reconstruction_quality,
    train_autoencoder,
)
from autotrace_ai.ml.events import window_grid  # noqa: E402
from autotrace_ai.ml.pipeline import feature_columns  # noqa: E402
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
        base_scenario_ids=tuple(f"b{index}" for index in range(12)),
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


def _moving_data() -> SequenceData:
    """Runs that differ only in when a step change happens."""
    data = _sequence_data()
    length = data.config.input_length
    steps = [10 + 5 * index for index in range(12)]
    values = torch.stack([(torch.arange(length) >= step).float() * 2 - 1 for step in steps])
    config = replace(data.config, max_epochs=150, patience=150, learning_rate=5e-3)
    return replace(data, values=values[:, :, None].repeat(1, 1, 6), config=config)


def test_the_model_learns_how_signals_change_over_time(tmp_path: Path) -> None:
    # Version 1 averaged over time: its reconstructions were constant, and runs that
    # differ only in timing had nearly the same latent vector.
    data = _moving_data()
    data = replace(data, partitions=("development", "validation", "evaluation") * 4)
    model, _, _ = train_autoencoder(data, tmp_path / "model.pt", dataset="toy")
    quality = reconstruction_quality(data, model)
    assert quality.model_mse < 0.5 * quality.flat_line_mse
    with torch.inference_mode():
        assert float(model(data.values)[:, 3:-3].std(dim=1).min()) > 0.3


def test_held_out_runs_do_not_influence_training(tmp_path: Path) -> None:
    data = _sequence_data()
    corrupted = data.values.clone()
    corrupted[8:] = 1e6
    models = [
        train_autoencoder(replace(data, values=values), tmp_path / f"{index}.pt", dataset="toy")
        for index, values in enumerate((data.values, data.values, corrupted))
    ]
    reference = models[0][0].state_dict()
    for model, history, _ in models[1:]:
        assert history == models[0][1]
        assert all(torch.equal(value, reference[k]) for k, value in model.state_dict().items())


def test_each_run_has_one_reproducible_latent_vector(tmp_path: Path) -> None:
    data = _sequence_data()
    model, _, _ = train_autoencoder(data, tmp_path / "model.pt", dataset="toy")
    loaded = load_checkpoint(tmp_path / "model.pt")[0]
    table = extract_embeddings(data, model)
    assert table.index.is_unique and tuple(table.index) == data.run_ids
    assert feature_columns(table) == [f"latent_{index:02d}" for index in range(8)]
    pd.testing.assert_frame_equal(table, extract_embeddings(data, loaded))


@pytest.mark.parametrize("after_s", [6.0, 6.1, 6.2, 6.3])
def test_every_sequence_length_is_restored(after_s: float) -> None:
    config = SequenceConfig(after_s=after_s, kernel_size=5)
    values = torch.zeros((2, config.input_length, 6))
    assert ConvAutoencoder(config)(values).shape == values.shape


def test_a_checkpoint_of_another_architecture_is_rejected(tmp_path: Path) -> None:
    torch.save({"model_state": {}}, tmp_path / "old.pt")
    with pytest.raises(ValueError, match="architecture version 1"):
        load_checkpoint(tmp_path / "old.pt")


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
