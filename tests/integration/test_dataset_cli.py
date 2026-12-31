"""Tests for the ``generate-dataset`` and ``dataset-summary`` commands and the recipes."""

import json
from pathlib import Path

import pytest

from autotrace_ai.cli import main
from autotrace_ai.ground_truth.dataset import DatasetConfig
from autotrace_ai.schemas.io import load_json
from autotrace_ai.schemas.scenario import ControllerParameters
from tests.conftest import REPO_ROOT

DATASET_DIR = REPO_ROOT / "configs" / "datasets"
RECIPES = sorted(DATASET_DIR.glob("*.json"))


@pytest.fixture
def recipe(tmp_path: Path) -> Path:
    data = json.loads((DATASET_DIR / "sample_v1.json").read_text(encoding="utf-8"))
    data |= {"name": "cli_test", "base_scenarios_per_type": 1}
    data |= {"development_percent": 100, "validation_percent": 0, "evaluation_percent": 0}
    path = tmp_path / "recipe.json"
    path.write_text(json.dumps(data), encoding="utf-8")
    return path


def test_recipes_exist_and_embed_the_v1_clean_controller() -> None:
    assert {path.stem for path in RECIPES} >= {"sample_v1", "initial_v1"}
    clean = load_json(REPO_ROOT / "configs" / "controllers" / "v1_clean.json", ControllerParameters)
    for path in RECIPES:
        config = load_json(path, DatasetConfig)
        assert config.name == path.stem
        assert config.controller == clean


def test_the_initial_recipe_plans_about_100_runs() -> None:
    config = load_json(DATASET_DIR / "initial_v1.json", DatasetConfig)
    assert 90 <= config.planned_run_count <= 120


def test_generate_resume_and_summarise(
    recipe: Path, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    store = tmp_path / "store"
    assert main(["generate-dataset", str(recipe), "--store", str(store), "--max-runs", "2"]) == 0
    out = capsys.readouterr().out
    assert "dataset       : cli_test (new)" in out
    assert "planned runs  : 6" in out
    assert "pending       : 4" in out
    assert "run the same command again" in out
    assert out.count("completed") == 2
    assert main(["generate-dataset", str(recipe), "--store", str(store), "--quiet"]) == 0
    out = capsys.readouterr().out
    assert "(resumed)" in out
    assert "executed      : 4 (0 simulation failures)" in out
    assert "completed" not in out
    assert main(["dataset-summary", "--store", str(store), "--validate", "--deep"]) == 0
    out = capsys.readouterr().out
    assert "runs             : 6 planned, 6 completed" in out
    assert "validation       : OK (6 runs, deep)" in out


def test_a_conflicting_recipe_is_refused(
    recipe: Path, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    store = tmp_path / "store"
    assert main(["generate-dataset", str(recipe), "--store", str(store), "--max-runs", "0"]) == 0
    data = json.loads(recipe.read_text(encoding="utf-8")) | {"seed": 1}
    recipe.write_text(json.dumps(data), encoding="utf-8")
    assert main(["generate-dataset", str(recipe), "--store", str(store)]) == 2
    assert "another recipe" in capsys.readouterr().err


def test_an_invalid_recipe_is_refused(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    path = tmp_path / "bad.json"
    path.write_text('{"name": "bad"}', encoding="utf-8")
    assert main(["generate-dataset", str(path), "--store", str(tmp_path / "s")]) == 2
    assert "cannot read the dataset recipe" in capsys.readouterr().err


def test_a_large_plan_needs_allow_large(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    data = json.loads((DATASET_DIR / "sample_v1.json").read_text(encoding="utf-8"))
    data |= {"base_scenarios_per_type": 100}
    path = tmp_path / "large.json"
    path.write_text(json.dumps(data), encoding="utf-8")
    assert main(["generate-dataset", str(path), "--store", str(tmp_path / "s")]) == 2
    assert "--allow-large" in capsys.readouterr().err


def test_summary_needs_a_store(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    assert main(["dataset-summary", "--store", str(tmp_path / "none")]) == 2
    assert "no experiment store" in capsys.readouterr().err


def test_summary_needs_a_dataset_name_when_the_store_holds_several(
    recipe: Path, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    store = tmp_path / "store"
    for name in ("first", "second"):
        data = json.loads(recipe.read_text(encoding="utf-8")) | {"name": name}
        recipe.write_text(json.dumps(data), encoding="utf-8")
        assert (
            main(["generate-dataset", str(recipe), "--store", str(store), "--max-runs", "0"]) == 0
        )
    capsys.readouterr()
    assert main(["dataset-summary", "--store", str(store)]) == 2
    assert "choose one with --dataset" in capsys.readouterr().err
    assert main(["dataset-summary", "--store", str(store), "--dataset", "third"]) == 2
    assert main(["dataset-summary", "--store", str(store), "--dataset", "first"]) == 0
    # Nothing executed yet: validation reports the pending runs.
    assert main(["dataset-summary", "--store", str(store), "--dataset", "first", "--validate"]) == 1
    assert "planned runs are still pending" in capsys.readouterr().out
