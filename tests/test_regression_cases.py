"""The committed regression cases, run in the simulator.

Every definition below ``regression/cases`` is picked up by itself; a new case needs no code.

A test named ``defective_version_still_fails`` passes *because* a simulated safety failure
occurs: the failure is the expected result, and the software test succeeds. If one of these
tests fails, either the software changed or a version no longer behaves as recorded.
"""

import functools
from datetime import UTC, datetime
from pathlib import Path

import pytest

from autotrace_ai.faults.regression import BackendSystemRunner
from autotrace_ai.regression.cases import load_cases
from autotrace_ai.regression.runner import SuiteOutcome, run_suite
from autotrace_ai.schemas import (
    RegressionCaseKind,
    RegressionComparison,
    RegressionOutcome,
    SystemVersion,
    Verdict,
    load_json,
    load_scenario,
)
from autotrace_ai.simulation.highway_env_backend import HighwayEnvBackend
from tests.conftest import REPO_ROOT, SCENARIO_DIR

CASES = {case.name: case for case in load_cases(REPO_ROOT / "regression" / "cases")}
FAILURES = [n for n, c in CASES.items() if c.kind is RegressionCaseKind.FAILURE]
NOMINAL = [n for n, c in CASES.items() if c.kind is RegressionCaseKind.NOMINAL]
SYSTEM_DIR = REPO_ROOT / "configs" / "systems"


def system(name: str) -> SystemVersion:
    return load_json(SYSTEM_DIR / f"{name}.json", SystemVersion)


@functools.cache
def suite() -> SuiteOutcome:
    with HighwayEnvBackend() as backend:
        return run_suite(
            tuple(CASES.values()),
            system("acc_v1_2"),
            BackendSystemRunner(backend),
            created_at_utc=datetime(2026, 1, 1, tzinfo=UTC),
        )


def comparison(name: str) -> RegressionComparison:
    return next(c for c in suite().report.comparisons if c.case_name == name)


@pytest.mark.parametrize("name", FAILURES)
def test_defective_version_still_fails_as_recorded(name: str) -> None:
    result = comparison(name)
    assert result.baseline.verdict is Verdict.FAIL
    assert result.recorded_behaviour_repeated, result.problems
    assert result.baseline.violated_requirement_ids == CASES[name].relevant_requirement_ids


@pytest.mark.parametrize("name", FAILURES)
def test_corrected_version_satisfies_every_requirement(name: str) -> None:
    result = comparison(name)
    assert result.candidate.verdict is Verdict.PASS
    assert result.outcome is RegressionOutcome.FIXED_FAILURE


@pytest.mark.parametrize("name", NOMINAL)
def test_corrected_version_still_passes_nominal_scenario(name: str) -> None:
    result = comparison(name)
    assert result.recorded_behaviour_repeated, result.problems
    assert result.outcome is RegressionOutcome.UNCHANGED_PASS


def test_failure_cases_cover_the_three_initial_defects() -> None:
    recorded = {CASES[name].recorded_system.name for name in FAILURES}
    assert recorded == {path.stem for path in SYSTEM_DIR.glob("acc_v1_1_*.json")}
    assert len(recorded) == 3


def test_nominal_cases_cover_every_scenario_the_reference_passes() -> None:
    hashes = {CASES[name].scenario_hash for name in NOMINAL}
    for path in SCENARIO_DIR.glob("*.json"):
        if path.stem not in ("cut_in_close", "cut_in_dense_traffic"):  # fail by themselves
            assert load_scenario(path).scenario_hash() in hashes, path.stem


def test_cases_record_the_committed_versions_and_judge_everything() -> None:
    for name, case in CASES.items():
        assert case.recorded_system == system(case.recorded_system.name), name
        ids = {r.requirement_id for r in case.scenario.safety_requirements}
        assert "SR-001" in ids  # collisions are always judged
    originals = {
        load_scenario(p).scenario_hash(): load_scenario(p) for p in SCENARIO_DIR.glob("*.json")
    }
    for name in FAILURES:
        source = originals[CASES[name].origin.original_scenario_hash or ""]
        # The minimized case is judged by the requirements of the scenario it came from.
        assert CASES[name].scenario.safety_requirements == source.safety_requirements


def test_system_files_are_named_after_their_version() -> None:
    paths: list[Path] = sorted(SYSTEM_DIR.glob("*.json"))
    assert [load_json(p, SystemVersion).name for p in paths] == [p.stem for p in paths]
    assert len({load_json(p, SystemVersion).system_hash() for p in paths}) == len(paths)
