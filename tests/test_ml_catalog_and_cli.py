"""The generated feature catalog, the analysis tables and the extract-features command."""

import shutil
from pathlib import Path

import pytest

from autotrace_ai.cli import main
from autotrace_ai.datasets.analysis import pair_overview, run_overview
from autotrace_ai.ml import catalog
from autotrace_ai.ml.features import FEATURES
from tests.conftest import REPO_ROOT

SAMPLE = REPO_ROOT / "datasets" / "sample"


def test_feature_catalog_is_up_to_date() -> None:
    documented = (REPO_ROOT / catalog.CATALOG_PATH).read_text(encoding="utf-8")
    assert documented == catalog.render(), (
        "docs/feature_catalog.md is stale; run: uv run python -m autotrace_ai.ml.catalog"
    )


def test_feature_catalog_documents_every_feature() -> None:
    text = catalog.render()
    for spec in FEATURES:
        assert f"| `{spec.name}` | {spec.unit} |" in text


def test_run_overview_joins_labels_for_analysis() -> None:
    runs = run_overview(SAMPLE, "sample_v1")
    assert len(runs) == 18
    assert runs["fault_type"].value_counts().to_dict() == {
        "nominal": 9,
        "braking_response_delay": 3,
        "distance_observation_bias": 3,
        "relative_velocity_observation_delay": 3,
    }
    assert set(runs["verdict"]) <= {"pass", "fail", "invalid"}
    assert runs.filter(like="param:").shape[1] >= 3
    assert runs["severity"].isna().sum() == 9  # nominal runs have no severity


def test_pair_overview_puts_nominal_and_faulty_side_by_side() -> None:
    pairs = pair_overview(SAMPLE, "sample_v1")
    assert len(pairs) == 9
    assert (pairs["faulty_fault_type"] != "nominal").all()
    assert pairs[["nominal_verdict", "faulty_verdict"]].notna().all().all()


def test_extract_features_command(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    store = tmp_path / "store"
    shutil.copytree(SAMPLE, store)
    assert main(["extract-features", "--store", str(store), "--assisted"]) == 0
    out = capsys.readouterr().out
    assert "feature set      : restricted (33 features)" in out
    assert "feature set      : assisted (12 features)" in out
    assert "runs             : 18 (0 skipped)" in out
    assert (store / "public" / "features" / "sample_v1").is_dir()
    assert (store / "ground_truth" / "features" / "sample_v1").is_dir()


def test_extract_features_needs_a_store(tmp_path: Path) -> None:
    assert main(["extract-features", "--store", str(tmp_path / "missing")]) == 2
