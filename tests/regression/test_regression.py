"""Regression framework: system versions, export, classification, storage, command, CI files."""

import functools
import itertools
import json
from collections.abc import Callable
from dataclasses import dataclass, field
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import pytest
import yaml
from pydantic import ValidationError

from autotrace_ai import cli
from autotrace_ai.faults.counterfactual import observe_original
from autotrace_ai.faults.minimization import run_minimization, save_minimization
from autotrace_ai.faults.regression import (
    BackendSystemRunner,
    export_minimization,
    load_suite,
    save_suite,
)
from autotrace_ai.ground_truth import FaultConfig, FaultType
from autotrace_ai.ground_truth.investigation import HiddenSetup
from autotrace_ai.interfaces.blind import SystemRunner
from autotrace_ai.regression.cases import ExportError, load_cases, nominal_case, save_case
from autotrace_ai.regression.report import SCOPE_NOTE, render_report
from autotrace_ai.regression.runner import SuiteOutcome, run_suite
from autotrace_ai.schemas import (
    FailureMode,
    GapMethod,
    MinimizationConfig,
    ObservedRun,
    Pipeline,
    RegressionCase,
    RegressionCaseKind,
    RegressionOutcome,
    RegressionReport,
    ScenarioConfig,
    SystemVersion,
    Verdict,
    load_json,
    load_scenario,
)
from autotrace_ai.simulation.highway_env_backend import HighwayEnvBackend
from autotrace_ai.storage.public import PublicStore
from autotrace_ai.systems.pipeline import build_system
from tests.conftest import FAULT_DIR, REPO_ROOT, SCENARIO_DIR

CREATED = datetime(2026, 1, 1, tzinfo=UTC)
SYSTEM_DIR = REPO_ROOT / "configs" / "systems"
CASE_DIR = REPO_ROOT / "regression" / "cases"
NOMINAL_FAULT = FaultConfig(fault_type=FaultType.NOMINAL)

FIXED = RegressionOutcome.FIXED_FAILURE
PERSISTENT = RegressionOutcome.PERSISTENT_FAILURE
NEW = RegressionOutcome.NEW_REGRESSION
UNCHANGED = RegressionOutcome.UNCHANGED_PASS
INVALID = RegressionOutcome.INVALID_COMPARISON


def system(name: str) -> SystemVersion:
    return load_json(SYSTEM_DIR / f"acc_{name}.json", SystemVersion)


@functools.cache
def cases() -> dict[str, RegressionCase]:
    return {case.name: case for case in load_cases(CASE_DIR)}


@functools.cache
def observed(system_name: str, scenario: str) -> ObservedRun:
    with HighwayEnvBackend() as backend:
        return BackendSystemRunner(backend).run(
            system(system_name), load_scenario(SCENARIO_DIR / f"{scenario}.json"), run_id="run"
        )


# Versions of the driving software.


@pytest.mark.parametrize("name", ["emergency_braking", "cut_in_traffic", "stop_and_go"])
def test_corrected_version_behaves_exactly_like_the_reference(name: str) -> None:
    reference, corrected = observed("v1_0", name), observed("v1_2", name)
    assert reference.verdict is corrected.verdict is Verdict.PASS
    assert reference.result is not None
    assert corrected.result is not None
    assert reference.result.samples == corrected.result.samples


def test_centre_gap_is_too_large_by_half_of_both_lengths() -> None:
    wrong, right = observed("v1_1_centre_gap", "stop_and_go"), observed("v1_2", "stop_and_go")
    assert wrong.result is not None
    assert right.result is not None
    first_wrong, first_right = wrong.result.samples[0], right.result.samples[0]
    assert first_wrong.observation.lead_distance_m is not None
    assert first_right.observation.lead_distance_m is not None
    difference_m = first_wrong.observation.lead_distance_m - first_right.observation.lead_distance_m
    assert difference_m == pytest.approx(5.0)


def test_brake_queue_delays_braking_and_not_driving() -> None:
    scenario = load_scenario(SCENARIO_DIR / "emergency_braking.json")
    slow, _ = build_system(system("v1_1_brake_queue"))
    fast, _ = build_system(system("v1_2"))
    recorded = observed("v1_2", "emergency_braking").result
    assert recorded is not None
    for controller in (slow, fast):
        controller.reset(scenario.controller, scenario.simulation.control_period_s)
    late = [slow.act(s.observation).acceleration_mps2 for s in recorded.samples]
    direct = [fast.act(s.observation).acceleration_mps2 for s in recorded.samples]
    steps = system("v1_1_brake_queue").brake_queue_steps
    assert min(direct) < 0.0
    assert [min(a, 0.0) for a in direct[:-steps]] == pytest.approx(
        [late[i + steps] - max(direct[i + steps], 0.0) for i in range(len(direct) - steps)]
    )
    slow.reset(scenario.controller, scenario.simulation.control_period_s)
    assert [slow.act(s.observation).acceleration_mps2 for s in recorded.samples] == late


def test_the_basic_pipeline_has_no_options() -> None:
    with pytest.raises(ValidationError, match="no options"):
        SystemVersion(name="x", pipeline=Pipeline.BASIC, gap_method=GapMethod.CENTRE_TO_CENTRE)
    renamed = system("v1_2").model_copy(update={"name": "other"})
    assert renamed.system_hash() == system("v1_2").system_hash()


# Classification, with a runner that hands out edited copies of real runs.


@dataclass
class ScriptedRunner:
    """Answers per system name with ``pass``, ``fail``, ``less``, ``more`` or ``invalid``."""

    answers: dict[str, str]
    simulator_name: str = "highway-env"
    simulator_version: str = field(default_factory=lambda: cases()["centre_gap"].simulator_version)
    requested: list[tuple[str, ScenarioConfig]] = field(default_factory=list)

    def run(self, system: SystemVersion, scenario: ScenarioConfig, *, run_id: str) -> ObservedRun:
        self.requested.append((system.name, scenario))
        kind = self.answers[system.name]
        if kind == "invalid":
            return ObservedRun(result=None, verdict=Verdict.INVALID, error="simulator crashed")
        run = observed("v1_1_centre_gap", "stop_and_go")
        assert run.result is not None
        assert run.signature is not None
        case = cases()["centre_gap"]
        metadata = run.result.metadata.model_copy(
            update={"run_id": run_id, "scenario_hash": scenario.scenario_hash()}
        )
        result = run.result.model_copy(update={"metadata": metadata})
        if kind == "pass":
            return ObservedRun(result=result, verdict=Verdict.PASS)
        signature = case.expected_signature
        assert signature is not None
        if kind != "fail":
            ids = {"less": ("SR-003",), "more": ("SR-001", "SR-002", "SR-003")}[kind]
            signature = signature.model_copy(update={"violated_requirement_ids": ids})
            if kind == "less":
                signature = signature.model_copy(
                    update={"failure_mode": FailureMode.DISTANCE_VIOLATION}
                )
            events = tuple(e for e in signature.event_pattern if e.requirement_id in (None, *ids))
            if kind == "more":
                extra = next(e for e in events if e.requirement_id == "SR-003")
                extra = extra.model_copy(update={"requirement_id": "SR-002"})
                events = tuple(sorted((*events, extra), key=lambda e: e.time_s))
            signature = signature.model_copy(update={"event_pattern": events})
        return ObservedRun(result=result, verdict=Verdict.FAIL, signature=signature)


def compare(before: str, after: str, **settings: Any) -> SuiteOutcome:
    runner = ScriptedRunner({"acc_v1_0": before, "acc_v1_2": after}, **settings)
    assert isinstance(runner, SystemRunner)
    return run_suite(
        [cases()["centre_gap"]],
        system("v1_2"),
        runner,
        created_at_utc=CREATED,
        baseline=system("v1_0"),
    )


@pytest.mark.parametrize(
    ("before", "after", "outcome"),
    [
        ("fail", "pass", FIXED),
        ("fail", "fail", PERSISTENT),
        ("fail", "less", PERSISTENT),
        ("fail", "more", NEW),
        ("less", "fail", NEW),
        ("pass", "fail", NEW),
        ("pass", "pass", UNCHANGED),
        ("invalid", "pass", INVALID),
        ("fail", "invalid", INVALID),
        ("invalid", "invalid", INVALID),
    ],
)
def test_comparisons_are_classified(before: str, after: str, outcome: RegressionOutcome) -> None:
    report = compare(before, after).report
    comparison = report.comparisons[0]
    assert comparison.outcome is outcome
    assert report.accepted == comparison.accepted == (outcome in (FIXED, UNCHANGED))
    assert comparison.recorded_behaviour_repeated is None  # another baseline than recorded


def test_another_simulator_version_is_not_comparable() -> None:
    comparison = compare("fail", "pass", simulator_version="9.9").report.comparisons[0]
    assert comparison.outcome is INVALID
    assert "9.9 is installed" in comparison.problems[0]


@pytest.mark.parametrize("behaviour", ["pass", "less", "more"])
def test_a_defective_version_that_does_not_fail_as_recorded_proves_nothing(behaviour: str) -> None:
    runner = ScriptedRunner({"acc_v1_1_centre_gap": behaviour, "acc_v1_2": "pass"})
    report = run_suite(
        [cases()["centre_gap"]], system("v1_2"), runner, created_at_utc=CREATED
    ).report
    comparison = report.comparisons[0]
    assert comparison.outcome is INVALID
    assert comparison.recorded_behaviour_repeated is False
    assert "did not repeat" in comparison.problems[0]
    assert not report.accepted


def test_both_versions_run_the_identical_scenario_and_equal_runs_happen_once() -> None:
    case = cases()["centre_gap"]
    runner = ScriptedRunner({"acc_v1_1_centre_gap": "fail", "acc_v1_2": "pass"})
    run_suite([case], system("v1_2"), runner, created_at_utc=CREATED)
    assert [name for name, _ in runner.requested] == ["acc_v1_1_centre_gap", "acc_v1_2"]
    assert all(scenario is case.scenario for _, scenario in runner.requested)
    same = ScriptedRunner({"acc_v1_1_centre_gap": "fail"})
    report = run_suite([case], case.recorded_system, same, created_at_utc=CREATED).report
    assert len(same.requested) == report.simulations_used == 1
    assert report.comparisons[0].outcome is PERSISTENT


# Outcomes with real runs of real versions.


def test_real_versions_give_persistent_and_new_failures() -> None:
    chosen = [cases()["brake_queue"], cases()["nominal_stop_and_go"]]
    with HighwayEnvBackend() as backend:
        runner = BackendSystemRunner(backend)
        still = run_suite(chosen, system("v1_1_brake_queue"), runner, created_at_utc=CREATED)
        other = run_suite(chosen, system("v1_1_centre_gap"), runner, created_at_utc=CREATED)
    assert [c.outcome for c in still.report.comparisons] == [PERSISTENT, UNCHANGED]
    assert [c.outcome for c in other.report.comparisons] == [FIXED, NEW]
    assert not still.report.accepted
    assert not other.report.accepted


# Export.


@functools.cache
def minimized(with_system: bool) -> Any:
    bias = FaultConfig(fault_type=FaultType.DISTANCE_OBSERVATION_BIAS, bias_m=8.0)
    setup = HiddenSetup(
        scenario=load_scenario(SCENARIO_DIR / "stop_and_go.json"),
        faults=(NOMINAL_FAULT if with_system else bias,),
        system=system("v1_1_centre_gap") if with_system else None,
    )
    with HighwayEnvBackend() as backend:
        original = observe_original(setup, backend)
        return run_minimization(
            setup, backend, MinimizationConfig(), original=original, created_at_utc=CREATED
        )


def test_a_minimized_failure_becomes_a_complete_definition(tmp_path: Path) -> None:
    folder = save_minimization(tmp_path / "min", *minimized(True))
    with HighwayEnvBackend() as backend:
        case = export_minimization(folder, "stop_too_close", backend)
    result = minimized(True)[0].result
    assert case.kind is RegressionCaseKind.FAILURE
    assert case.scenario == result.minimized_scenario
    assert case.recorded_system == system("v1_1_centre_gap")
    assert case.relevant_requirement_ids == ("SR-001", "SR-003")
    assert case.expected_signature is not None
    assert case.seed == case.scenario.simulation.seed
    assert case.origin.minimization_id == result.minimization_id
    assert case.origin.original_scenario_hash == result.original.scenario_hash
    path = save_case(case, tmp_path / "cases")
    assert load_cases(tmp_path / "cases") == (case,)
    with pytest.raises(FileExistsError, match="delete it first"):
        save_case(case, tmp_path / "cases")
    path.rename(path.with_name("other.json"))
    with pytest.raises(ValueError, match="holds the case"):
        load_cases(tmp_path / "cases")
    with pytest.raises(ValueError, match="no regression cases"):
        load_cases(tmp_path / "empty")


def test_an_injected_fault_is_not_attributed_to_a_version(tmp_path: Path) -> None:
    folder = save_minimization(tmp_path, *minimized(False))
    with HighwayEnvBackend() as backend:
        with pytest.raises(ExportError, match="name one with --system"):
            export_minimization(folder, "x", backend)
        with pytest.raises(ExportError, match="does not show the minimized failure"):
            export_minimization(folder, "x", backend, system=system("v1_2"))


def test_a_failed_run_is_no_nominal_case() -> None:
    name = "stop_and_go"
    with pytest.raises(ExportError, match="verdict is fail"):
        nominal_case(
            "x",
            load_scenario(SCENARIO_DIR / f"{name}.json"),
            observed("v1_1_centre_gap", name),
            system("v1_1_centre_gap"),
        )


def _loosen(data: dict[str, Any]) -> None:
    for requirement in data["scenario"]["safety_requirements"]:
        if requirement["requirement_id"] == "SR-003":
            requirement["threshold"] = 0.1


def _drop(data: dict[str, Any]) -> None:
    data["scenario"]["safety_requirements"].pop()


def _seed(data: dict[str, Any]) -> None:
    data["seed"] += 1


def _irrelevant(data: dict[str, Any]) -> None:
    data["relevant_requirement_ids"] = ["SR-001"]


def _nominal(data: dict[str, Any]) -> None:
    data["kind"] = "nominal"


@pytest.mark.parametrize(
    ("edit", "message"),
    [
        (_loosen, "scenario_hash"),
        (_drop, "scenario_hash"),
        (_seed, "seed"),
        (_irrelevant, "relevant_requirement_ids"),
        (_nominal, "signature"),
    ],
)
def test_a_weakened_or_edited_definition_is_rejected(
    edit: Callable[[dict[str, Any]], None], message: str
) -> None:
    data = json.loads(cases()["centre_gap"].model_dump_json())
    RegressionCase.model_validate_json(json.dumps(data))
    edit(data)
    with pytest.raises(ValidationError, match=message):
        RegressionCase.model_validate_json(json.dumps(data))


# Storage and report.


def test_a_stored_report_loads_and_its_outcomes_are_checked_again(tmp_path: Path) -> None:
    outcome = compare("fail", "pass")
    root = save_suite(tmp_path, outcome)
    save_suite(tmp_path, outcome)  # running a suite again is not an error
    assert load_suite(root) == outcome.report
    with PublicStore(root, read_only=True) as public:
        assert public.run_ids() == sorted(outcome.runs)
    data = json.loads(outcome.report.model_dump_json())
    data["comparisons"][0]["outcome"] = "unchanged_pass"
    with pytest.raises(ValidationError, match="the runs show fixed_failure"):
        RegressionReport.model_validate_json(json.dumps(data))


@pytest.mark.parametrize("answers", list(itertools.product(["invalid", "pass"], repeat=2)))
def test_runs_that_failed_are_stored_too(tmp_path: Path, answers: tuple[str, str]) -> None:
    outcome = compare(*answers)
    assert load_suite(save_suite(tmp_path, outcome)) == outcome.report


def test_report_separates_expected_failures_from_the_result() -> None:
    runner = ScriptedRunner({"acc_v1_1_centre_gap": "fail", "acc_v1_2": "pass"})
    report = run_suite(
        [cases()["centre_gap"]], system("v1_2"), runner, created_at_utc=CREATED
    ).report
    text = render_report(report)
    assert "1 of 1 (wanted, not test errors)" in text
    assert "suite PASSED" in text
    assert SCOPE_NOTE in text
    assert "not a safety validation" in SCOPE_NOTE


# Command.


def _run_command(tmp_path: Path, candidate: str, *names: str) -> list[str]:
    folder = tmp_path / "cases"
    for name in names:
        save_case(cases()[name], folder)
    return [
        "regression",
        "run",
        "--cases",
        str(folder),
        "--candidate",
        str(SYSTEM_DIR / f"acc_{candidate}.json"),
        "--output",
        str(tmp_path / "out"),
    ]


def test_command_accepts_the_corrected_version(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    arguments = _run_command(tmp_path, "v1_2", "centre_gap", "nominal_stop_and_go")
    assert cli.main(arguments) == cli.EXIT_OK
    out = capsys.readouterr().out
    assert "centre_gap: fixed failure" in out
    assert "nominal_stop_and_go: unchanged pass" in out
    assert "suite PASSED" in out
    assert load_suite(next((tmp_path / "out").iterdir())).accepted


def test_command_has_its_own_exit_code_for_an_unsatisfied_suite(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    arguments = _run_command(tmp_path, "v1_1_centre_gap", "centre_gap", "nominal_stop_and_go")
    code = cli.main(arguments)
    assert code == cli.EXIT_NOT_SATISFIED
    assert code not in (cli.EXIT_OK, cli.EXIT_SIMULATION_FAILED, cli.EXIT_INVALID_INPUT)
    out = capsys.readouterr().out
    assert "persistent failure" in out
    assert "new regression" in out
    assert "suite NOT PASSED" in out


def test_command_minimizes_a_version_and_exports_the_case(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    version = str(SYSTEM_DIR / "acc_v1_1_centre_gap.json")
    scenario = str(SCENARIO_DIR / "stop_and_go.json")
    folder = tmp_path / "min"
    arguments = ["minimize", scenario, "--system", version, "--output", str(folder)]
    assert cli.main(arguments) == cli.EXIT_OK
    export = ["regression", "export", "--name", "found", "--output", str(tmp_path / "cases")]
    source = ["--minimization", str(next(folder.iterdir()))]
    assert cli.main([*export, *source]) == cli.EXIT_OK
    assert "failure case written" in capsys.readouterr().out
    assert load_cases(tmp_path / "cases")[0].recorded_system.name == "acc_v1_1_centre_gap"
    for extra, message in (
        (source, "delete it first"),
        (["--nominal", scenario], "needs --system"),
        (["--nominal", scenario, "--system", version], "does not pass this scenario"),
        (["--minimization", str(tmp_path / "none")], "file not found"),
    ):
        assert cli.main([*export, *extra]) == cli.EXIT_INVALID_INPUT
        assert message in capsys.readouterr().err


def test_command_reports_unusable_input(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    run = ["regression", "run", "--cases", str(tmp_path)]
    assert cli.main(run) == cli.EXIT_INVALID_INPUT
    assert "no regression cases" in capsys.readouterr().err
    assert cli.main([*run[:2], "--candidate", str(tmp_path / "x.json")]) == cli.EXIT_INVALID_INPUT
    assert "file not found" in capsys.readouterr().err
    fault = str(FAULT_DIR / "nominal.json")
    assert cli.main([*run[:2], "--candidate", fault]) == cli.EXIT_INVALID_INPUT
    assert "invalid input" in capsys.readouterr().err


# Continuous integration files.

WORKFLOWS = sorted((REPO_ROOT / ".github" / "workflows").glob("*.yml"))


@pytest.mark.parametrize("path", WORKFLOWS, ids=lambda p: p.stem)
def test_workflows_need_no_secret_gpu_or_paid_runner(path: Path) -> None:
    text = path.read_text(encoding="utf-8")
    assert "secrets." not in text
    assert "api_key" not in text.lower()
    workflow = yaml.safe_load(text)
    assert workflow["permissions"] == {"contents": "read"}
    allowed = {"ubuntu-latest", "windows-latest"}  # free standard runners, without a GPU
    for job in workflow["jobs"].values():
        machines = job.get("strategy", {}).get("matrix", {}).get("os", [job["runs-on"]])
        assert set(machines) <= allowed


def test_workflows_cover_every_required_step() -> None:
    text = "\n".join(path.read_text(encoding="utf-8") for path in WORKFLOWS)
    for needed in (
        "uv sync --locked",
        "ruff check",
        "ruff format --check",
        "mypy",
        "pytest",
        "--cov",
        "autotrace-ai simulate",
        "autotrace-ai regression run",
        "actions/upload-artifact",
    ):
        assert needed in text, needed
    assert "continue-on-error" not in text
