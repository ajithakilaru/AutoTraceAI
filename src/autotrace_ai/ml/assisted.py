"""Simulator-assisted features: computed with the simulator's true kinematics.

These features use ground truth that no vehicle has: the true clearance and relative
velocity of the vehicle ahead, and its true acceleration. They are an upper-bound
reference for what perfect knowledge of the physical situation adds, and a check of the
restricted features. They are never an input of blind diagnosis, and this module is
not a blind module (``tests/integration/test_boundary.py``).

What is read, and what is not:

* only the columns in :data:`ASSISTED_COLUMNS` (features) and
  :data:`SEQUENCE_COLUMNS` (autoencoder sequences) of each run's telemetry table
  (``ground_truth/telemetry/<run_id>.parquet``), plus the public catalog for the
  dataset's runs and scenarios;
* never the ground-truth catalog (fault labels, safety evaluations, plans), the
  signal traces or the vehicle traces;
* never the columns in :data:`EXCLUDED_COLUMNS`: the ideal-sensor and applied-command
  values are the fault layer's own input and output, so their difference *is* the
  injected fault value.

The residual features (observed minus true) are nevertheless close proxies of an
injected observation fault, which is why the whole set is simulation-only.

The safety features reuse the oracle's functions in :mod:`autotrace_ai.safety.metrics`,
so they equal the stored safety metrics.
"""

from collections.abc import Callable
from pathlib import Path
from typing import Any, Final

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

from autotrace_ai.ml.events import ALIGNMENT_TOLERANCE_S
from autotrace_ai.ml.features import (
    NAN,
    FeatureConfig,
    FeatureSet,
    feature_names,
)
from autotrace_ai.ml.pipeline import (
    FeatureTableManifest,
    RunFeatures,
    build_table,
    is_current,
    make_manifest,
    manifest_path,
    read_table,
    table_path,
    write_table,
)
from autotrace_ai.ml.signals import BoolArray, FloatArray, RunSignals
from autotrace_ai.safety.metrics import (
    brake_responses,
    critical_exposure_intervals,
    min_distance,
    min_time_headway,
    min_time_to_collision,
)
from autotrace_ai.safety.series import SafetySeries
from autotrace_ai.schemas.scenario import ScenarioConfig
from autotrace_ai.storage.layout import StoreLayout
from autotrace_ai.storage.public import PublicStore

ASSISTED_COLUMNS: Final = (
    "time_s",
    "ego_speed_mps",
    "ego_acceleration_mps2",
    "target_id",
    "target_speed_mps",
    "target_acceleration_mps2",
    "true_distance_m",
    "true_relative_velocity_mps",
    "observed_lead_detected",
    "observed_distance_m",
    "observed_relative_velocity_mps",
    "collision",
    "collision_actor_id",
)
"""The only telemetry-table columns the features read."""

SEQUENCE_COLUMNS: Final = {
    "true_ego_speed_mps": "ego_speed_mps",
    "true_ego_acceleration_mps2": "ego_acceleration_mps2",
    "true_distance_m": "true_distance_m",
    "true_relative_velocity_mps": "true_relative_velocity_mps",
    "target_acceleration_mps2": "target_acceleration_mps2",
    "requested_acceleration_mps2": "requested_acceleration_mps2",
}
"""Autoencoder channel to telemetry-table column. With ``time_s``, the only columns
:func:`assisted_sequence_loader` reads."""

EXCLUDED_COLUMNS: Final = (
    "ideal_distance_m",
    "ideal_relative_velocity_mps",
    "applied_acceleration_mps2",
)
"""Fault-layer columns that are never read: their difference to the observed or
commanded value is the injected fault value itself."""


def _floats(values: list[Any]) -> FloatArray:
    return np.array([np.nan if value is None else float(value) for value in values])


def read_true_columns(
    root: Path, run_id: str, names: tuple[str, ...] = ASSISTED_COLUMNS
) -> dict[str, list[Any]]:
    """Read the named columns of a run's telemetry table.

    Raises:
        FileNotFoundError: If the run has no telemetry table.
    """
    path = StoreLayout(root).resolve(StoreLayout.private_telemetry(run_id))
    if not path.is_file():
        raise FileNotFoundError(path)
    columns: dict[str, list[Any]] = pq.read_table(path, columns=list(names)).to_pydict()
    return columns


def assisted_sequence_loader(
    root: Path, channels: tuple[str, ...], grid: FloatArray
) -> Callable[[str, float], tuple[FloatArray, BoolArray]]:
    """Return a loader of event-aligned true-kinematics sequences for the autoencoder.

    Args:
        root: Experiment store directory.
        channels: Channel names, keys of :data:`SEQUENCE_COLUMNS`.
        grid: Times relative to the anchor event, in seconds.

    Returns:
        A function of run ID and anchor time that gives ``(steps, channels)`` values,
        NaN where missing, and which steps the run has a sample for.
    """
    columns_read = ("time_s", *(SEQUENCE_COLUMNS[name] for name in channels))

    def load(run_id: str, anchor_time_s: float) -> tuple[FloatArray, BoolArray]:
        columns = read_true_columns(root, run_id, columns_read)
        times = _floats(columns["time_s"])
        wanted = anchor_time_s + grid
        index = np.searchsorted(times, wanted - ALIGNMENT_TOLERANCE_S)
        clipped = np.minimum(index, len(times) - 1)
        present = (index < len(times)) & (np.abs(times[clipped] - wanted) <= ALIGNMENT_TOLERANCE_S)
        values = np.stack(
            [
                np.where(present, _floats(columns[name])[clipped], np.nan)
                for name in columns_read[1:]
            ],
            axis=1,
        )
        return values, present

    return load


def safety_series(columns: dict[str, list[Any]], period_s: float) -> SafetySeries:
    """Build the oracle's input series from the true-kinematics columns."""

    def optional(name: str) -> tuple[float | None, ...]:
        return tuple(None if value is None else float(value) for value in columns[name])

    return SafetySeries(
        time_s=tuple(float(value) for value in columns["time_s"]),
        sampling_period_s=period_s,
        ego_speed_mps=optional("ego_speed_mps"),
        ego_acceleration_mps2=optional("ego_acceleration_mps2"),
        target_id=tuple(None if value is None else str(value) for value in columns["target_id"]),
        distance_m=optional("true_distance_m"),
        target_speed_mps=optional("target_speed_mps"),
        target_acceleration_mps2=optional("target_acceleration_mps2"),
        collision=tuple(bool(value) for value in columns["collision"]),
        collision_actor_id=tuple(
            None if value is None else str(value) for value in columns["collision_actor_id"]
        ),
    )


def _metric(value: float | None) -> float:
    return NAN if value is None else float(value)


def _residual_stats(observed: FloatArray, true: FloatArray) -> tuple[float, float, float]:
    """Return mean, standard deviation and largest magnitude of observed minus true."""
    residual = observed - true
    finite = residual[np.isfinite(residual)]
    if not finite.size:
        return NAN, NAN, NAN
    return float(finite.mean()), float(finite.std()), float(np.abs(finite).max())


def assisted_features(
    columns: dict[str, list[Any]], period_s: float, config: FeatureConfig | None = None
) -> dict[str, float]:
    """Compute every simulator-assisted feature of one run from its true columns.

    Returns:
        One value per name in ``feature_names(FeatureSet.ASSISTED)``, NaN where undefined.
    """
    config = config or FeatureConfig()
    safety = config.safety
    series = safety_series(columns, period_s)
    observed_distance = _floats(columns["observed_distance_m"])
    true_distance = _floats(columns["true_distance_m"])
    observed_speed = _floats(columns["observed_relative_velocity_mps"])
    true_speed = _floats(columns["true_relative_velocity_mps"])
    distance_mean, distance_std, distance_max = _residual_stats(observed_distance, true_distance)
    speed_residual = observed_speed - true_speed
    finite_speed = speed_residual[np.isfinite(speed_residual)]
    responses = brake_responses(series, safety)
    target_acceleration = _floats(columns["target_acceleration_mps2"])
    closing = -true_speed
    values = {
        "true_min_ttc_s": _metric(min_time_to_collision(series, safety).value),
        "true_min_clearance_m": _metric(min_distance(series).value),
        "true_min_time_headway_s": _metric(min_time_headway(series, safety).value),
        "true_critical_ttc_duration_s": float(
            sum(end - start for start, end in critical_exposure_intervals(series, safety))
        ),
        "distance_observation_residual_mean_m": distance_mean,
        "distance_observation_residual_std_m": distance_std,
        "distance_observation_residual_max_abs_m": distance_max,
        "relative_velocity_residual_rms_mps": (
            float(np.sqrt(np.mean(finite_speed**2))) if finite_speed.size else NAN
        ),
        "relative_velocity_residual_max_abs_mps": (
            float(np.abs(finite_speed).max()) if finite_speed.size else NAN
        ),
        "true_brake_response_time_s": max(
            (response.duration_s for response in responses), default=NAN
        ),
        "target_max_deceleration_mps2": (
            float(np.nanmax(np.maximum(0.0, -target_acceleration)))
            if np.isfinite(target_acceleration).any()
            else NAN
        ),
        "true_max_closing_speed_mps": (
            float(np.nanmax(closing)) if np.isfinite(closing).any() else NAN
        ),
    }
    return {name: values[name] for name in feature_names(FeatureSet.ASSISTED)}


def assisted_run_features(root: Path, config: FeatureConfig) -> RunFeatures:
    """Return the per-run function of the assisted set for the store at ``root``."""

    def compute(run_id: str, signals: RunSignals, scenario: ScenarioConfig) -> dict[str, float]:
        columns = read_true_columns(root, run_id)
        return assisted_features(columns, scenario.simulation.control_period_s, config)

    return compute


def assisted_feature_table(
    root: Path,
    dataset: str,
    config: FeatureConfig | None = None,
    *,
    recompute: bool = False,
    write: bool = True,
) -> tuple[pd.DataFrame, FeatureTableManifest]:
    """Return the simulator-assisted feature table of a dataset, extracting it if needed.

    The table is cached in the ground-truth half of the store. Its metadata columns
    are the same as those of the restricted table.

    Raises:
        FileNotFoundError: If the store has no public catalog or a run has no telemetry table.
        KeyError: If the dataset is not recorded.
    """
    config = config or FeatureConfig()
    path = table_path(StoreLayout(root), dataset, FeatureSet.ASSISTED)
    with PublicStore(root, read_only=True) as store:
        if dataset not in store.dataset_names():
            raise KeyError(f"dataset {dataset!r} is not in the store")
        expected = [run_id for run_id, _, _ in store.dataset_runs(dataset)]
        if not recompute and path.is_file() and manifest_path(path).is_file():
            table, manifest = read_table(path)
            if is_current(manifest, FeatureSet.ASSISTED, config, expected):
                return table, manifest
        names = feature_names(FeatureSet.ASSISTED)
        table, skipped = build_table(store, dataset, names, assisted_run_features(root, config))
    manifest = make_manifest(dataset, FeatureSet.ASSISTED, config, table, skipped)
    if write:
        write_table(path, table, manifest)
    return table, manifest
