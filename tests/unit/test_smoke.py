"""Smoke tests for the project foundation."""

import importlib
from pathlib import Path

import pytest
from pydantic import ValidationError

import autotrace_ai
from autotrace_ai.config import AutoTraceConfig, PathsConfig, config_hash, load_config

REPO_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_CONFIG = REPO_ROOT / "configs" / "default.yaml"

SUBPACKAGES = [
    "agents",
    "counterfactual",
    "dashboard",
    "diagnosis",
    "faults",
    "minimization",
    "regression",
    "safety",
    "simulation",
    "storage",
    "systems",
    "telemetry",
]


def test_package_has_version() -> None:
    assert autotrace_ai.__version__


@pytest.mark.parametrize("name", SUBPACKAGES)
def test_subpackage_imports(name: str) -> None:
    importlib.import_module(f"autotrace_ai.{name}")


def test_default_config_file_matches_model_defaults() -> None:
    assert load_config(DEFAULT_CONFIG) == AutoTraceConfig()


def test_empty_config_file_gives_defaults(tmp_path: Path) -> None:
    path = tmp_path / "empty.yaml"
    path.write_text("", encoding="utf-8")
    assert load_config(path) == AutoTraceConfig()


def test_unknown_key_is_rejected(tmp_path: Path) -> None:
    path = tmp_path / "bad.yaml"
    path.write_text("not_a_setting: 1\n", encoding="utf-8")
    with pytest.raises(ValidationError):
        load_config(path)


def test_config_hash_ignores_key_order(tmp_path: Path) -> None:
    reordered = tmp_path / "reordered.yaml"
    reordered.write_text(
        "paths:\n  runs_dir: data/runs\n  data_dir: data\n"
        "reproducibility:\n  seed: 42\nschema_version: 1\n",
        encoding="utf-8",
    )
    assert config_hash(load_config(reordered)) == config_hash(load_config(DEFAULT_CONFIG))


def test_config_hash_changes_with_seed() -> None:
    other = AutoTraceConfig.model_validate({"reproducibility": {"seed": 43}})
    assert config_hash(other) != config_hash(AutoTraceConfig())


def test_paths_serialize_with_forward_slashes() -> None:
    dumped = PathsConfig(runs_dir=Path("data") / "runs").model_dump(mode="json")
    assert dumped["runs_dir"] == "data/runs"
