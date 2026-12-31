"""The versioned feature pipeline on the sample store, and leakage prevention.

Every test works on a copy of ``datasets/sample``; the committed store is never written.
"""

import shutil
from pathlib import Path
from typing import Any

import duckdb
import pandas as pd
import pyarrow.parquet as pq
import pytest

from autotrace_ai.ml import pipeline
from autotrace_ai.ml.assisted import (
    ASSISTED_COLUMNS,
    EXCLUDED_COLUMNS,
    assisted_feature_table,
)
from autotrace_ai.ml.features import FeatureConfig, FeatureSet, feature_names
from autotrace_ai.ml.pipeline import (
    FEATURE_PIPELINE_VERSION,
    META_COLUMNS,
    feature_columns,
    restricted_feature_table,
    spec_hash,
    table_path,
)
from autotrace_ai.ml.preprocessing import check_grouping
from autotrace_ai.storage.layout import StoreLayout
from autotrace_ai.storage.public import PublicStore
from tests.conftest import REPO_ROOT

SAMPLE = REPO_ROOT / "datasets" / "sample"
DATASET = "sample_v1"


@pytest.fixture
def store(tmp_path: Path) -> Path:
    root = tmp_path / "store"
    shutil.copytree(SAMPLE, root)
    return root


@pytest.fixture(scope="module")
def restricted() -> pd.DataFrame:
    table, _ = restricted_feature_table(SAMPLE, DATASET, write=False)
    return table


@pytest.fixture(scope="module")
def assisted() -> pd.DataFrame:
    table, _ = assisted_feature_table(SAMPLE, DATASET, write=False)
    return table


def test_restricted_table_layout(restricted: pd.DataFrame) -> None:
    with PublicStore(SAMPLE, read_only=True) as public:
        runs = public.dataset_runs(DATASET)
    assert list(restricted.index) == sorted(run_id for run_id, _, _ in runs)
    assert list(restricted.columns[: len(META_COLUMNS)]) == list(META_COLUMNS)
    assert feature_columns(restricted) == list(feature_names(FeatureSet.RESTRICTED))
    partitions = {run_id: partition.value for run_id, _, partition in runs}
    assert restricted["partition"].to_dict() == partitions
    check_grouping(restricted)


def test_tables_are_stored_in_their_half_with_a_manifest(store: Path) -> None:
    layout = StoreLayout(store)
    _, manifest = restricted_feature_table(store, DATASET)
    path = table_path(layout, DATASET, FeatureSet.RESTRICTED)
    assert path.is_relative_to(layout.public_dir) and path.is_file()
    assert f"v{FEATURE_PIPELINE_VERSION}" in path.name
    assert manifest.pipeline_version == FEATURE_PIPELINE_VERSION
    assert manifest.spec_hash == spec_hash(FeatureSet.RESTRICTED, FeatureConfig())
    assert manifest.run_count == 18 and manifest.skipped_run_ids == ()
    assisted_feature_table(store, DATASET)
    private = table_path(layout, DATASET, FeatureSet.ASSISTED)
    assert private.is_relative_to(layout.private_dir) and private.is_file()
    assert not list(layout.public_dir.rglob("assisted*")), "assisted features leaked to public"


def test_a_current_table_is_reused_and_a_changed_spec_recomputes(
    store: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    first, manifest = restricted_feature_table(store, DATASET)

    def fail(*args: Any, **kwargs: Any) -> Any:
        raise AssertionError("a current table must be reused")

    with monkeypatch.context() as patch:
        patch.setattr(pipeline, "build_table", fail)
        again, same = restricted_feature_table(store, DATASET)
    pd.testing.assert_frame_equal(first, again)
    assert same == manifest
    changed = FeatureConfig(brake_threshold_mps2=2.0)
    _, other = restricted_feature_table(store, DATASET, changed)
    assert other.spec_hash != manifest.spec_hash


def test_extraction_is_deterministic(store: Path, restricted: pd.DataFrame) -> None:
    _, first = restricted_feature_table(store, DATASET, recompute=True, write=False)
    _, second = restricted_feature_table(store, DATASET, recompute=True, write=False)
    assert first.content_hash == second.content_hash == pipeline.content_hash(restricted)


def test_restricted_features_need_only_the_public_half(
    tmp_path: Path, restricted: pd.DataFrame
) -> None:
    public_only = tmp_path / "public_only"
    shutil.copytree(SAMPLE / "public", public_only / "public")
    table, _ = restricted_feature_table(public_only, DATASET, write=False)
    pd.testing.assert_frame_equal(table, restricted)


def test_assisted_features_never_open_labels_traces_or_signals(
    store: Path, assisted: pd.DataFrame
) -> None:
    private = StoreLayout(store).private_dir
    for name in ("ground_truth.duckdb", "traces", "signals", "manifests"):
        target = private / name
        if target.is_dir():
            shutil.rmtree(target)
        else:
            target.unlink()
    table, _ = assisted_feature_table(store, DATASET, write=False)
    pd.testing.assert_frame_equal(table, assisted)


def test_assisted_features_read_only_the_allowed_columns(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    assert not set(ASSISTED_COLUMNS) & set(EXCLUDED_COLUMNS)
    requested: list[tuple[Path, list[str] | None]] = []
    real = pq.read_table

    def spy(path: Any, columns: list[str] | None = None, **kwargs: Any) -> Any:
        requested.append((Path(path), columns))
        return real(path, columns=columns, **kwargs)

    # pyarrow.parquet is shared with the public reader: keep only ground-truth files.
    monkeypatch.setattr(pq, "read_table", spy)
    assisted_feature_table(SAMPLE, DATASET, write=False, recompute=True)
    private = StoreLayout(SAMPLE).private_dir.resolve()
    reads = [
        (path, columns) for path, columns in requested if path.resolve().is_relative_to(private)
    ]
    assert len(reads) == 18
    for path, columns in reads:
        assert path.parent.name == "telemetry", path
        assert columns is not None, "the assisted reader must name its columns"
        assert set(columns) <= set(ASSISTED_COLUMNS)


def test_assisted_safety_features_equal_the_oracle(assisted: pd.DataFrame) -> None:
    con = duckdb.connect(str(StoreLayout(SAMPLE).private_catalog), read_only=True)
    try:
        oracle = con.execute(
            "SELECT run_id, min_time_to_collision_s, min_distance_m, min_time_headway_s, "
            "time_below_critical_ttc_s, max_brake_response_time_s FROM evaluations"
        ).df()
    finally:
        con.close()
    joined = assisted.join(oracle.set_index("run_id"))
    pairs = {
        "true_min_ttc_s": "min_time_to_collision_s",
        "true_min_clearance_m": "min_distance_m",
        "true_min_time_headway_s": "min_time_headway_s",
        "true_critical_ttc_duration_s": "time_below_critical_ttc_s",
        "true_brake_response_time_s": "max_brake_response_time_s",
    }
    for feature, metric in pairs.items():
        pd.testing.assert_series_equal(
            joined[feature], joined[metric], check_names=False, check_exact=False, rtol=1e-12
        )


LABEL_COLUMNS = {
    "verdict",
    "fault_type",
    "fault_code",
    "severity",
    "role",
    "delay_s",
    "bias_m",
    "activation_time_s",
    "restored_components",
    "intervention_json",
    "collision",
    "collision_time_s",
    "failure_mode",
    "termination_reason",
    "execution_status",
}
"""Label and outcome columns of the store's catalogs."""
LABEL_WORDS = ("fault", "verdict", "label", "intervention", "restor", "bias", "inject")


@pytest.mark.parametrize("table_name", ["restricted", "assisted"])
def test_feature_tables_carry_no_labels(table_name: str, request: pytest.FixtureRequest) -> None:
    table: pd.DataFrame = request.getfixturevalue(table_name)
    for column in table.columns:
        assert column not in LABEL_COLUMNS, column
        assert not any(word in column for word in LABEL_WORDS), column


def test_nominal_runs_have_no_observation_residual(assisted: pd.DataFrame) -> None:
    con = duckdb.connect(str(StoreLayout(SAMPLE).private_catalog), read_only=True)
    try:
        nominal = {
            row[0]
            for row in con.execute(
                "SELECT run_id FROM labels WHERE fault_type = 'nominal'"
            ).fetchall()
        }
    finally:
        con.close()
    residual = assisted.loc[sorted(nominal), "distance_observation_residual_mean_m"]
    # Nominal sensors see the true gap except while lead and target differ (lane changes).
    assert (residual.abs() < 0.5).mean() > 0.7
