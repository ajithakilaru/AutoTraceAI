"""Tests for the quick demo, the release evaluation and the files bundled with them."""

import json
import subprocess
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest
import yaml

from autotrace_ai.benchmarks import release
from autotrace_ai.benchmarks.release import ReleaseSettings, run_sections
from autotrace_ai.benchmarks.release_report import render_report
from autotrace_ai.cli import main
from autotrace_ai.faults import quick_demo
from autotrace_ai.ground_truth.dataset import DatasetConfig
from autotrace_ai.hashing import model_hash
from autotrace_ai.ml.features import FeatureConfig, FeatureSet
from autotrace_ai.ml.pipeline import spec_hash
from autotrace_ai.schemas.diagnosis import DiagnosisModel
from autotrace_ai.schemas.io import load_json
from autotrace_ai.schemas.safety import Verdict
from tests.conftest import REPO_ROOT

RECIPES = REPO_ROOT / "configs" / "datasets"
KEYS = ("OPENAI_API_KEY", "OPENROUTER_API_KEY", "ANTHROPIC_API_KEY")


def _settings(tmp_path: Path, **changes: Any) -> ReleaseSettings:
    values: dict[str, Any] = {
        "root": REPO_ROOT,
        "store": tmp_path / "store",
        "output": tmp_path / "release",
        "training_recipe": RECIPES / "large_v1.json",
        "test_recipe": RECIPES / "release_test_v1.json",
    }
    return ReleaseSettings(**(values | changes))


def test_the_quick_demo_runs_the_complete_workflow_without_a_key(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    monkeypatch.chdir(REPO_ROOT)
    for name in KEYS:
        monkeypatch.delenv(name, raising=False)
    output = tmp_path / "demo"
    assert main(["quick-demo", "--output", str(output)]) == 0
    assert "8 of 8 steps as expected" in capsys.readouterr().out
    summary = (output / "summary.md").read_text(encoding="utf-8")
    assert summary.count("| as expected |") == 8


def test_the_quick_demo_stops_at_the_first_wrong_result(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    monkeypatch.chdir(REPO_ROOT)
    calls: list[list[str]] = []

    def says_nothing(command: list[str]) -> int:
        calls.append(command)
        return 0

    assert not quick_demo.run_quick_demo(tmp_path / "demo", says_nothing)
    assert len(calls) == 1
    assert "0 of 8 steps as expected" in capsys.readouterr().out


def test_the_quick_demo_never_replaces_a_folder_of_the_user(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    monkeypatch.chdir(REPO_ROOT)
    (tmp_path / "notes.txt").write_text("mine", encoding="utf-8")
    assert main(["quick-demo", "--output", str(tmp_path)]) == 2
    assert "was not made by the quick demo" in capsys.readouterr().err
    assert (tmp_path / "notes.txt").read_text(encoding="utf-8") == "mine"


def test_the_bundled_model_fits_the_current_features() -> None:
    model = load_json(REPO_ROOT / quick_demo.MODEL, DiagnosisModel)
    assert model.feature_spec_hash == spec_hash(FeatureSet.RESTRICTED, FeatureConfig())
    assert model.dataset == "large_v1"


def test_sample_and_test_scenarios_occur_in_no_other_recipe() -> None:
    scenarios = {
        path.stem: release._scenarios(load_json(path, DatasetConfig))
        for path in RECIPES.glob("*.json")
    }
    for name in ("sample_v1", "release_test_v1"):
        for other, hashes in scenarios.items():
            assert other == name or not scenarios[name] & hashes, f"{name} and {other}"


def test_the_test_recipe_holds_evaluation_runs_only(tmp_path: Path) -> None:
    assert load_json(RECIPES / "release_test_v1.json", DatasetConfig).evaluation_percent == 100
    settings = _settings(tmp_path, test_recipe=RECIPES / "sample_v1.json")
    with pytest.raises(ValueError, match="evaluation runs only"):
        release.datasets(settings)


def test_sections_are_stored_reused_and_repeated_on_request(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    calls: list[int] = []

    def section(settings: ReleaseSettings) -> dict[str, Any]:
        calls.append(1)
        return {"runs": 2, "identical": 1, "different": ["a / b"], "digest": "0"}

    monkeypatch.setitem(release.SECTIONS, "determinism", section)
    settings = _settings(tmp_path)
    quiet: list[str] = []
    first = run_sections(settings, ["determinism"], log=quiet.append)
    assert run_sections(settings, ["determinism"], log=quiet.append) == first
    assert len(calls) == 1
    run_sections(settings, ["determinism"], rerun=True, log=quiet.append)
    # A result of other settings is never shown as one of these.
    changed = _settings(tmp_path, minimizations_per_type=1)
    assert run_sections(changed, [], log=quiet.append) == {}
    assert len(calls) == 2
    report = render_report(first, command="the command")
    assert "1 of 2 runs" in report
    assert "- Different: a / b" in report
    assert report.count("**Not run.**") == len(release.SECTIONS) - 1


def test_a_different_run_is_noticed(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    setups = release._example_setups(REPO_ROOT)
    monkeypatch.setattr(release, "_example_setups", lambda root: setups[:2])
    result = release.determinism(_settings(tmp_path))
    assert (result["runs"], result["identical"]) == (2, 2)
    assert release._run_digest(setups[0][1]) != release._run_digest(setups[-1][1])


def test_the_command_rejects_unknown_sections(capsys: pytest.CaptureFixture[str]) -> None:
    assert main(["release-benchmark", "--only", "everything"]) == 2
    assert "unknown sections" in capsys.readouterr().err


@pytest.mark.parametrize(
    ("options", "address"), [([], "127.0.0.1"), (["--address", "0.0.0.0"], "0.0.0.0")]
)
def test_the_dashboard_listens_on_this_machine_by_default(
    options: list[str], address: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    commands: list[list[str]] = []

    def record(command: list[str], check: bool) -> subprocess.CompletedProcess[bytes]:
        commands.append(command)
        return subprocess.CompletedProcess(command, 0)

    monkeypatch.setattr(subprocess, "run", record)
    assert main(["dashboard", *options]) == 0
    assert f"--server.address={address}" in commands[0]
    # Otherwise Streamlit looks up the public address of the machine at an outside service.
    assert ("--browser.serverAddress=localhost" in commands[0]) == (address == "0.0.0.0")


def test_the_container_is_restricted() -> None:
    compose = yaml.safe_load((REPO_ROOT / "docker-compose.yml").read_text(encoding="utf-8"))
    for service in compose["services"].values():
        assert service["read_only"] is True
        assert service["cap_drop"] == ["ALL"]
        assert "env_file" not in service
        assert "environment" not in service
    assert compose["services"]["demo"]["network_mode"] == "none"
    assert all(p.startswith("127.0.0.1:") for p in compose["services"]["dashboard"]["ports"])
    dockerfile = (REPO_ROOT / "Dockerfile").read_text(encoding="utf-8")
    assert "\nUSER autotrace\n" in dockerfile
    assert "COPY . " not in dockerfile
    ignored = (REPO_ROOT / ".dockerignore").read_text(encoding="utf-8").split()
    assert "*" in ignored
    assert not [line for line in ignored if ".env" in line]


def test_the_deployment_workflow_checks_both_installations() -> None:
    path = REPO_ROOT / ".github" / "workflows" / "deployment.yml"
    text = path.read_text(encoding="utf-8")
    for needed in (
        "uv sync --locked --no-dev",
        "autotrace-ai quick-demo",
        "docker compose build",
        "docker compose run --rm demo",
        "_stcore/health",
    ):
        assert needed in text, needed
    assert "continue-on-error" not in text
    assert "push: true" not in json.dumps(yaml.safe_load(text))


def _small_recipe(path: Path, **changes: Any) -> Path:
    data = json.loads((RECIPES / "sample_v1.json").read_text(encoding="utf-8"))
    data |= {"development_percent": 0, "validation_percent": 0, "evaluation_percent": 100}
    path.write_text(json.dumps(data | changes), encoding="utf-8")
    return path


def test_a_test_scenario_that_was_used_before_stops_the_evaluation(tmp_path: Path) -> None:
    training = _small_recipe(tmp_path / "a.json", name="known")
    repeated = _small_recipe(tmp_path / "b.json", name="repeated")
    settings = _settings(tmp_path, training_recipe=training, test_recipe=repeated, max_runs=0)
    with pytest.raises(ValueError, match="were used before"):
        release.datasets(settings)
    fresh = _small_recipe(tmp_path / "c.json", name="fresh", seed=987654321)
    settings = _settings(tmp_path, training_recipe=training, test_recipe=fresh, max_runs=2)
    found = release.datasets(settings)
    assert found["shared_scenarios"]["known"] == 0
    assert found["test"]["runs"] == found["training"]["runs"] == 2


def test_minimized_failures_are_checked_independently(tmp_path: Path) -> None:
    result = release.minimization(_settings(tmp_path, minimizations_per_type=1))
    assert [c["scenario_type"] for c in result["cases"]] == [
        "emergency_braking",
        "cut_in",
        "stop_and_go",
    ]
    for case in result["cases"]:
        assert case["independently_preserved"]
        assert case["after"] < case["before"]
    stored = {"key": {"package_version": "x", "simulator_version": "y"}, "wall_time_s": 1.0}
    report = render_report({"minimization": stored | {"result": result}}, command="c")
    assert "| all | 3 | 3 |" in report
    assert "this check differ: none" in report


def test_another_failure_is_not_the_same_failure() -> None:
    def observed(verdict: Verdict, actor: str) -> Any:
        signature = SimpleNamespace(
            failure_mode="collision", affected_actor_id=actor, violated_requirement_ids=["SR-001"]
        )
        return SimpleNamespace(verdict=verdict, signature=signature)

    original = observed(Verdict.FAIL, "lead")
    assert release._same_failure(original, observed(Verdict.FAIL, "lead"))
    assert not release._same_failure(original, observed(Verdict.FAIL, "other"))
    assert not release._same_failure(original, observed(Verdict.PASS, "lead"))


def test_the_published_report_is_complete() -> None:
    report = (REPO_ROOT / "benchmarks" / "release_results.md").read_text(encoding="utf-8")
    assert "**Not run.**" not in report
    assert "72 of 72 runs" in report
    config = load_json(RECIPES / "release_test_v1.json", DatasetConfig)
    assert model_hash(config) in report
