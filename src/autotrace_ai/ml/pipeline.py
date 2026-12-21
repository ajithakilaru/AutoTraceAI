"""The versioned feature extraction pipeline: one feature table per dataset and feature set.

A feature table has one row per run of a dataset, indexed by ``run_id``. The first
columns are the metadata in :data:`META_COLUMNS` (grouping, partition, scenario type,
trace length), then the features in registry order. Metadata columns are never model
inputs: :func:`feature_columns` returns the inputs.

Versioning:

* :data:`FEATURE_PIPELINE_VERSION` changes whenever a feature definition changes;
* the **specification hash** covers the version, the feature specifications of the set
  and the :class:`~autotrace_ai.ml.features.FeatureConfig`;
* a table is written with a :class:`FeatureTableManifest` that records both, the
  feature names, the run count, the library versions and a content hash.

:func:`restricted_feature_table` re-uses a stored table only if its manifest has the
same specification hash and the same runs; otherwise it extracts again.

Where tables are stored:

* restricted features, computed from public data only, in the public half:
  ``<store>/public/features/<dataset>/restricted-v<version>.parquet``;
* simulator-assisted features in the ground-truth half (see
  :mod:`autotrace_ai.ml.assisted`), because they are derived from true kinematics.

This module reads only the public half of a store.
"""

import json
from collections.abc import Callable, Sequence
from importlib.metadata import version
from pathlib import Path
from typing import Final, Literal

import numpy as np
import pandas as pd
from pydantic import Field

from autotrace_ai import __version__
from autotrace_ai.hashing import canonical_json, sha256_hex
from autotrace_ai.ml.events import anchor_event
from autotrace_ai.ml.features import (
    FEATURES,
    FeatureConfig,
    FeatureSet,
    feature_names,
    restricted_features,
)
from autotrace_ai.ml.signals import RunSignals, load_signals
from autotrace_ai.schemas.base import StrictModel
from autotrace_ai.schemas.scenario import ScenarioConfig
from autotrace_ai.storage.layout import StoreLayout
from autotrace_ai.storage.public import PublicStore

FEATURE_PIPELINE_VERSION: Final = "1.0.0"
"""Version of the feature definitions. Raise it whenever a feature's value can change."""

META_COLUMNS: Final = (
    "base_scenario_id",
    "partition",
    "scenario_type",
    "sample_count",
    "duration_s",
    "anchor_time_s",
)
"""Metadata columns of a feature table, before the features. Never model inputs.

``sample_count`` and ``duration_s`` describe the trace; a run that ends early ended in a
collision, so they are outcome-related and must not be used as features either.
"""

LIBRARIES: Final = ("numpy", "pandas", "scikit-learn", "pyarrow")
"""Libraries whose versions a manifest records."""


class FeatureTableManifest(StrictModel):
    """How a stored feature table was produced."""

    schema_version: Literal[1] = Field(default=1, description="Schema version.")
    dataset: str = Field(min_length=1, max_length=64, description="Dataset the table covers.")
    feature_set: FeatureSet = Field(description="Feature set of the table.")
    pipeline_version: str = Field(description="FEATURE_PIPELINE_VERSION that produced it.")
    spec_hash: str = Field(
        description="SHA-256 of the pipeline version, the set's feature specifications and "
        "the extraction settings."
    )
    config: FeatureConfig = Field(description="Extraction settings.")
    feature_names: tuple[str, ...] = Field(description="Feature columns, in order.")
    run_count: int = Field(ge=0, description="Rows of the table.")
    skipped_run_ids: tuple[str, ...] = Field(
        default=(), description="Runs of the dataset without telemetry (failed simulations)."
    )
    run_ids_hash: str = Field(description="SHA-256 of the sorted run identifiers in the table.")
    content_hash: str = Field(description="SHA-256 of the table's values, as CSV text.")
    software_versions: dict[str, str] = Field(
        description="autotrace-ai and library versions that produced the table."
    )


def spec_hash(feature_set: FeatureSet, config: FeatureConfig) -> str:
    """Return the specification hash of a feature set under ``config``."""
    specs = [
        {
            "name": spec.name,
            "unit": spec.unit,
            "availability": spec.availability.value,
            "definition": spec.definition,
        }
        for spec in FEATURES
        if spec.feature_set is feature_set
    ]
    text = json.dumps(
        {
            "version": FEATURE_PIPELINE_VERSION,
            "set": feature_set.value,
            "specs": specs,
            "config": json.loads(canonical_json(config)),
        },
        sort_keys=True,
        separators=(",", ":"),
    )
    return sha256_hex(text)


def software_versions() -> dict[str, str]:
    """Return the package and library versions recorded in a manifest."""
    return {"autotrace-ai": __version__, **{name: version(name) for name in LIBRARIES}}


def feature_columns(table: pd.DataFrame) -> list[str]:
    """Return the feature (model input) columns of a feature table, in order."""
    return [column for column in table.columns if column not in META_COLUMNS]


def content_hash(table: pd.DataFrame) -> str:
    """Return a platform-independent hash of a table's index, columns and values."""
    text = table.to_csv(float_format=repr, lineterminator="\n")
    return sha256_hex(text)


def run_ids_hash(run_ids: Sequence[str]) -> str:
    """Return the hash of a set of run identifiers."""
    return sha256_hex("\n".join(sorted(run_ids)))


def table_path(layout: StoreLayout, dataset: str, feature_set: FeatureSet) -> Path:
    """Return where a feature table is stored: public half for restricted features."""
    half = layout.public_dir if feature_set is FeatureSet.RESTRICTED else layout.private_dir
    name = f"{feature_set.value}-v{FEATURE_PIPELINE_VERSION}"
    return half / "features" / dataset / f"{name}.parquet"


def manifest_path(path: Path) -> Path:
    """Return the manifest file of the feature table at ``path``."""
    return path.with_suffix(".json")


def write_table(path: Path, table: pd.DataFrame, manifest: FeatureTableManifest) -> None:
    """Write a feature table and its manifest, each atomically."""
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + ".tmp")
    table.to_parquet(temporary, engine="pyarrow", index=True)
    temporary.replace(path)
    manifest_file = manifest_path(path)
    temporary = manifest_file.with_name(manifest_file.name + ".tmp")
    temporary.write_text(manifest.model_dump_json(indent=2) + "\n", encoding="utf-8")
    temporary.replace(manifest_file)


def read_table(path: Path) -> tuple[pd.DataFrame, FeatureTableManifest]:
    """Read a feature table and its manifest.

    Raises:
        FileNotFoundError: If either file is missing.
    """
    manifest = FeatureTableManifest.model_validate_json(
        manifest_path(path).read_text(encoding="utf-8")
    )
    return pd.read_parquet(path, engine="pyarrow"), manifest


RunFeatures = Callable[[str, RunSignals, ScenarioConfig], dict[str, float]]
"""Computes one run's features from its signals and scenario."""


def build_table(
    store: PublicStore,
    dataset: str,
    names: Sequence[str],
    run_features: RunFeatures,
) -> tuple[pd.DataFrame, tuple[str, ...]]:
    """Compute one row per run of ``dataset`` and return the table and the skipped runs.

    Runs without public telemetry (failed simulations) are skipped and listed.
    """
    scenarios: dict[str, ScenarioConfig] = {}
    rows: list[dict[str, object]] = []
    skipped: list[str] = []
    for run_id, base_scenario_id, partition in store.dataset_runs(dataset):
        row = store.run_row(run_id)
        if row["telemetry_path"] is None:
            skipped.append(run_id)
            continue
        scenario_hash = row["scenario_hash"]
        if scenario_hash not in scenarios:
            scenarios[scenario_hash] = store.load_scenario(scenario_hash)
        scenario = scenarios[scenario_hash]
        signals = load_signals(store, run_id)
        anchor = anchor_event(scenario)
        values = run_features(run_id, signals, scenario)
        rows.append(
            {
                "run_id": run_id,
                "base_scenario_id": base_scenario_id,
                "partition": partition.value,
                "scenario_type": row["scenario_type"],
                "sample_count": len(signals),
                "duration_s": signals.duration_s,
                "anchor_time_s": np.nan if anchor is None else anchor.time_s,
                **{name: values[name] for name in names},
            }
        )
    columns = ["run_id", *META_COLUMNS, *names]
    table = pd.DataFrame(rows, columns=columns).set_index("run_id").sort_index()
    for name in names:
        table[name] = table[name].astype("float64")
    return table, tuple(skipped)


def make_manifest(
    dataset: str,
    feature_set: FeatureSet,
    config: FeatureConfig,
    table: pd.DataFrame,
    skipped: Sequence[str],
) -> FeatureTableManifest:
    """Return the manifest of a freshly built table."""
    return FeatureTableManifest(
        dataset=dataset,
        feature_set=feature_set,
        pipeline_version=FEATURE_PIPELINE_VERSION,
        spec_hash=spec_hash(feature_set, config),
        config=config,
        feature_names=feature_names(feature_set),
        run_count=len(table),
        skipped_run_ids=tuple(skipped),
        run_ids_hash=run_ids_hash(list(table.index)),
        content_hash=content_hash(table),
        software_versions=software_versions(),
    )


def is_current(
    manifest: FeatureTableManifest,
    feature_set: FeatureSet,
    config: FeatureConfig,
    expected_run_ids: Sequence[str],
) -> bool:
    """Whether a stored table matches the current specification and the dataset's runs."""
    stored_ids = set(expected_run_ids) - set(manifest.skipped_run_ids)
    return manifest.spec_hash == spec_hash(
        feature_set, config
    ) and manifest.run_ids_hash == run_ids_hash(sorted(stored_ids))


def restricted_run_features(config: FeatureConfig) -> RunFeatures:
    """Return the per-run function of the restricted set under ``config``."""

    def compute(run_id: str, signals: RunSignals, scenario: ScenarioConfig) -> dict[str, float]:
        return restricted_features(
            signals, anchor_event(scenario), scenario.simulation.control_period_s, config
        )

    return compute


def restricted_feature_table(
    root: Path,
    dataset: str,
    config: FeatureConfig | None = None,
    *,
    recompute: bool = False,
    write: bool = True,
) -> tuple[pd.DataFrame, FeatureTableManifest]:
    """Return the restricted feature table of a dataset, extracting it if needed.

    Only the public half of the store is read. The table is cached in the public half
    unless ``write`` is False.

    Args:
        root: Store root.
        dataset: Dataset name.
        config: Extraction settings; the defaults if ``None``.
        recompute: Extract again even if a current table is stored.
        write: Store a freshly extracted table.

    Raises:
        FileNotFoundError: If the store has no public catalog.
        KeyError: If the dataset is not recorded.
    """
    config = config or FeatureConfig()
    layout = StoreLayout(root)
    path = table_path(layout, dataset, FeatureSet.RESTRICTED)
    with PublicStore(root, read_only=True) as store:
        if dataset not in store.dataset_names():
            raise KeyError(f"dataset {dataset!r} is not in the store")
        expected = [run_id for run_id, _, _ in store.dataset_runs(dataset)]
        if not recompute and path.is_file() and manifest_path(path).is_file():
            table, manifest = read_table(path)
            if is_current(manifest, FeatureSet.RESTRICTED, config, expected):
                return table, manifest
        names = feature_names(FeatureSet.RESTRICTED)
        table, skipped = build_table(store, dataset, names, restricted_run_features(config))
    manifest = make_manifest(dataset, FeatureSet.RESTRICTED, config, table, skipped)
    if write:
        write_table(path, table, manifest)
    return table, manifest
