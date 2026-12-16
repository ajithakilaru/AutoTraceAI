"""Tests for the ``autotrace-ai simulate`` command."""

import runpy
from pathlib import Path
from typing import Any

import pytest

from autotrace_ai.cli import main
from tests.conftest import REPO_ROOT, SCENARIO_DIR

EMERGENCY = str(SCENARIO_DIR / "emergency_braking.json")


def test_simulate_prints_a_summary(capsys: pytest.CaptureFixture[str]) -> None:
    assert main(["simulate", EMERGENCY]) == 0
    out = capsys.readouterr().out
    assert "emergency_braking_highway" in out
    assert "physics       : 20 Hz (time step 0.05 s)" in out
    assert "control       : 10 Hz (period 0.1 s, 2 physics steps per control step)" in out
    assert "termination   :" in out


def test_simulate_reports_a_collision(capsys: pytest.CaptureFixture[str]) -> None:
    assert main(["simulate", EMERGENCY, "--controller", "constant"]) == 0
    assert "termination   : collision at" in capsys.readouterr().out


def test_seed_override_changes_the_hash(capsys: pytest.CaptureFixture[str]) -> None:
    main(["simulate", EMERGENCY, "--seed", "7"])
    out = capsys.readouterr().out
    assert "seed          : 7" in out
    assert "6731e659" not in out


@pytest.mark.parametrize(
    "arguments",
    [
        ["simulate", "missing.json"],
        ["simulate", EMERGENCY, "--seed", "-1"],
        ["simulate", EMERGENCY, "--controller", "constant", "--acceleration-mps2", "50"],
        ["simulate", EMERGENCY, "--gif-every", "0"],
    ],
)
def test_invalid_input_exits_with_2(
    arguments: list[str], capsys: pytest.CaptureFixture[str]
) -> None:
    assert main(arguments) == 2
    assert "error:" in capsys.readouterr().err


def test_simulator_failure_exits_with_1_and_prints_no_result(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    from autotrace_ai.simulation import highway_env_backend

    def broken_simulate(self: Any, action: Any = None) -> None:
        raise ValueError("physics exploded")

    monkeypatch.setattr(highway_env_backend._ScenarioEnv, "_simulate", broken_simulate)
    assert main(["simulate", EMERGENCY]) == 1
    captured = capsys.readouterr()
    assert "simulation failed" in captured.err
    assert "termination" not in captured.out


@pytest.mark.render
def test_simulate_writes_a_gif(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    monkeypatch.delenv("SDL_VIDEODRIVER", raising=False)
    gif = tmp_path / "demo.gif"
    assert (
        main(
            ["simulate", str(SCENARIO_DIR / "cut_in.json"), "--gif", str(gif), "--gif-every", "10"]
        )
        == 0
    )
    assert gif.read_bytes().startswith(b"GIF89a")
    assert "(21 frames)" in capsys.readouterr().out  # steps 0, 10, ..., 200


def test_smoke_example_runs(capsys: pytest.CaptureFixture[str]) -> None:
    runpy.run_path(str(REPO_ROOT / "examples" / "simulation_smoke.py"), run_name="__main__")
    assert "emergency_braking_highway:" in capsys.readouterr().out
