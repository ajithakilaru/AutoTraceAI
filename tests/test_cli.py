"""Tests for the ``autotrace-ai simulate``, ``compare`` and ``evaluate`` commands."""

import json
import runpy
from pathlib import Path
from typing import Any

import pytest

from autotrace_ai.cli import main
from autotrace_ai.ground_truth import FaultType
from tests.conftest import FAULT_DIR, REPO_ROOT, SCENARIO_DIR

EMERGENCY = str(SCENARIO_DIR / "emergency_braking.json")
STOP_AND_GO = str(SCENARIO_DIR / "stop_and_go.json")
BIAS = str(FAULT_DIR / "distance_observation_bias.json")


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
        ["simulate", "--scenario", EMERGENCY],
        ["simulate", EMERGENCY, "--scenario", EMERGENCY],  # same file twice is accepted
    ],
)
def test_scenario_can_be_given_with_the_option(
    arguments: list[str], capsys: pytest.CaptureFixture[str]
) -> None:
    assert main(arguments) == 0
    assert "emergency_braking_highway" in capsys.readouterr().out


@pytest.mark.parametrize(
    "arguments",
    [
        ["simulate"],
        ["simulate", EMERGENCY, "--scenario", str(SCENARIO_DIR / "cut_in.json")],
        ["simulate", "missing.json"],
        ["simulate", "--scenario", "missing.json"],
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


def test_paired_fault_example_runs(capsys: pytest.CaptureFixture[str]) -> None:
    runpy.run_path(str(REPO_ROOT / "examples" / "paired_fault_run.py"), run_name="__main__")
    out = capsys.readouterr().out
    assert "F02 +8 m : collision at 8.55 s" in out
    assert "identical to the nominal run: True" in out


def test_severity_sweep_example_runs() -> None:
    module = runpy.run_path(str(REPO_ROOT / "examples" / "fault_severity_sweep.py"))
    rows = module["sweep"](["stop_and_go"], {FaultType.DISTANCE_OBSERVATION_BIAS: (8.0,)})
    assert rows[2:] == [
        "| stop_and_go | F00 nominal | completed | 4.96 | - |",
        "| stop_and_go | F02 +8 m | collision at 8.55 s | 0.00 | - |",
    ]


def test_summary_reports_controller_states_and_aeb(capsys: pytest.CaptureFixture[str]) -> None:
    assert main(["simulate", EMERGENCY]) == 0
    out = capsys.readouterr().out
    assert "controller    : acc_aeb v1_clean, set speed 30 m/s" in out
    assert "states        : 0.0 s following, 6.0 s emergency_braking, 9.6 s stopped" in out
    assert "AEB           : active from 6.0 s" in out


def test_controller_parameters_file_replaces_the_tuning(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    v1_clean = REPO_ROOT / "configs" / "controllers" / "v1_clean.json"
    assert main(["simulate", EMERGENCY, "--controller-parameters", str(v1_clean)]) == 0
    same = capsys.readouterr().out
    assert main(["simulate", EMERGENCY]) == 0
    assert same.splitlines()[:3] == capsys.readouterr().out.splitlines()[:3]  # same hash

    no_aeb = json.loads(v1_clean.read_text(encoding="utf-8")) | {
        "name": "acc_only",
        "aeb_enabled": False,
    }
    path = tmp_path / "acc_only.json"
    path.write_text(json.dumps(no_aeb), encoding="utf-8")
    assert main(["simulate", EMERGENCY, "--controller-parameters", str(path)]) == 0
    out = capsys.readouterr().out
    assert "acc_aeb acc_only" in out
    assert "termination   : collision at" in out


def test_missing_controller_parameters_file_exits_with_2(
    capsys: pytest.CaptureFixture[str],
) -> None:
    assert main(["simulate", EMERGENCY, "--controller-parameters", "missing.json"]) == 2
    assert "file not found: missing.json" in capsys.readouterr().err


def test_simulate_writes_a_plot(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    path = tmp_path / "plots" / "run.png"
    assert main(["simulate", EMERGENCY, "--plot", str(path)]) == 0
    assert path.read_bytes()[:8] == b"\x89PNG\r\n\x1a\n"
    assert f"plot          : {path}" in capsys.readouterr().out


# --- compare ------------------------------------------------------------------------


def test_compare_reports_both_runs(capsys: pytest.CaptureFixture[str]) -> None:
    assert main(["compare", STOP_AND_GO, "--fault", BIAS]) == 0
    out = capsys.readouterr().out
    assert "fault         : F02 distance_observation_bias, bias +8 m, active from 0 s" in out
    assert "(same for both runs)" in out
    assert "collision at 8.55 s" in out  # the fault run
    assert "completed" in out  # the nominal run
    assert "first effect  : controller signals differ from 0.00 s" in out
    assert "no safety verdicts" in out


def test_compare_restoring_the_faulty_component_removes_the_effect(
    capsys: pytest.CaptureFixture[str],
) -> None:
    arguments = ["compare", STOP_AND_GO, "--fault", BIAS, "--restore", "distance_sensing"]
    assert main(arguments) == 0
    out = capsys.readouterr().out
    assert "restored      : distance_sensing" in out
    assert "effect        : none; the two runs are bit-identical" in out


def test_compare_writes_a_plot(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    plot = tmp_path / "pair.png"
    assert main(["compare", "--scenario", STOP_AND_GO, "--fault", BIAS, "--plot", str(plot)]) == 0
    assert plot.read_bytes().startswith(b"\x89PNG")
    assert f"plot          : {plot}" in capsys.readouterr().out


@pytest.mark.parametrize(
    "arguments",
    [
        ["compare", "--fault", BIAS],
        ["compare", STOP_AND_GO, "--fault", "missing.json"],
        ["compare", STOP_AND_GO, "--fault", EMERGENCY],  # not a fault file
        ["compare", STOP_AND_GO, "--fault", BIAS, "--seed", "-3"],
    ],
)
def test_compare_rejects_invalid_input(
    arguments: list[str], capsys: pytest.CaptureFixture[str]
) -> None:
    assert main(arguments) == 2
    assert "error:" in capsys.readouterr().err


def test_compare_needs_a_fault_and_a_known_component() -> None:
    with pytest.raises(SystemExit):
        main(["compare", STOP_AND_GO])
    with pytest.raises(SystemExit):
        main(["compare", STOP_AND_GO, "--fault", BIAS, "--restore", "steering"])


def test_compare_refuses_an_infeasible_scenario(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    data = json.loads((SCENARIO_DIR / "emergency_braking.json").read_text(encoding="utf-8"))
    data["ego"]["initial_position_m"] = 1.0  # rear of the ego before the road start
    path = tmp_path / "scenario.json"
    path.write_text(json.dumps(data), encoding="utf-8")
    assert main(["compare", str(path), "--fault", BIAS]) == 2
    assert "not feasible" in capsys.readouterr().err


SAFETY_DIR = REPO_ROOT / "configs" / "safety"
EXTENDED = str(SAFETY_DIR / "requirements_extended.json")
DELAY = str(FAULT_DIR / "braking_response_delay.json")


def test_evaluate_passes_a_nominal_run(capsys: pytest.CaptureFixture[str]) -> None:
    assert main(["evaluate", EMERGENCY]) == 0
    out = capsys.readouterr().out
    assert "telemetry     : 201 samples at 10 Hz (control period 0.1 s)" in out
    assert "oracle        : eval_v1" in out
    assert "  min clearance           : 32.61 m at 9.60 s (lead)" in out
    assert "  SR-002 min_time_to_collision >= 1.5 s: SATISFIED" in out
    assert "verdict       : PASS" in out
    assert "failure mode" not in out
    assert "fault         :" not in out


def test_evaluate_fails_a_faulty_run_and_prints_the_signature(
    capsys: pytest.CaptureFixture[str], tmp_path: Path
) -> None:
    plot = tmp_path / "trace.png"
    assert main(["evaluate", STOP_AND_GO, "--fault", BIAS, "--plot", str(plot)]) == 0
    out = capsys.readouterr().out
    assert "fault         : F02 distance_observation_bias, bias +8 m" in out
    assert "verdict       : FAIL (first violation at 8.10 s)" in out
    assert "failure mode  : collision, affected actor lead, violated SR-001, SR-003" in out
    assert "    8.55 s  collision (lead)" in out
    assert "synthetic fault, a research construct" in out
    assert plot.read_bytes()[:4] == b"\x89PNG"


def test_evaluate_with_another_requirement_set(capsys: pytest.CaptureFixture[str]) -> None:
    cut_in = str(SCENARIO_DIR / "cut_in.json")
    assert main(["evaluate", cut_in, "--fault", DELAY]) == 0
    assert "verdict       : PASS" in capsys.readouterr().out
    assert main(["evaluate", cut_in, "--fault", DELAY, "--requirements", EXTENDED]) == 0
    out = capsys.readouterr().out
    assert "requirements  : set 'extended_v1'" in out
    assert "SR-005 max_brake_response_time <= 1 s: VIOLATED from 6.30 s (cut_in_vehicle)" in out
    assert "verdict       : FAIL" in out


def test_evaluate_with_other_oracle_settings(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    settings = json.loads((SAFETY_DIR / "eval_v1.json").read_text(encoding="utf-8"))
    settings |= {"name": "eval_wide", "critical_ttc_s": 6.0}
    path = tmp_path / "settings.json"
    path.write_text(json.dumps(settings), encoding="utf-8")
    assert main(["evaluate", EMERGENCY, "--config", str(path)]) == 0
    out = capsys.readouterr().out
    assert "oracle        : eval_wide" in out
    assert "time below critical TTC : 0.00 s" not in out


@pytest.mark.parametrize(
    "arguments",
    [
        ["evaluate"],
        ["evaluate", EMERGENCY, "--requirements", "missing.json"],
        ["evaluate", EMERGENCY, "--requirements", BIAS],  # not a requirement set
        ["evaluate", EMERGENCY, "--config", EMERGENCY],  # not oracle settings
        ["evaluate", EMERGENCY, "--fault", EMERGENCY],  # not a fault file
    ],
)
def test_evaluate_rejects_invalid_input(
    arguments: list[str], capsys: pytest.CaptureFixture[str]
) -> None:
    assert main(arguments) == 2
    assert "error:" in capsys.readouterr().err


def test_safety_report_example_runs() -> None:
    module = runpy.run_path(str(REPO_ROOT / "examples" / "safety_metrics_report.py"))
    results = module["run_cases"]([("cut_in_close", "nominal"), ("cut_in", "nominal")])
    text = module["report"](results)
    assert "| cut_in_close | FAIL | 6.05 s | 0.00 m |" in text
    assert "| cut_in | PASS | no | 20.05 m |" in text
    assert "| cut_in_close | FAIL | 5.30 s | collision | cut_in_vehicle |" in text
