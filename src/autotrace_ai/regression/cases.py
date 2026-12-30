"""Creating and loading regression test definitions."""

from pathlib import Path

from autotrace_ai.minimization.predicate import criterion_of, differences
from autotrace_ai.schemas.investigation import ObservedRun
from autotrace_ai.schemas.io import load_json, save_json
from autotrace_ai.schemas.minimization import MinimizationResult, MinimizationStatus
from autotrace_ai.schemas.regression import (
    RegressionCase,
    RegressionCaseKind,
    RegressionOrigin,
)
from autotrace_ai.schemas.safety import Verdict
from autotrace_ai.schemas.scenario import ScenarioConfig
from autotrace_ai.schemas.system import SystemVersion


class ExportError(ValueError):
    """A run cannot be turned into a regression case."""


def case_from_minimization(
    name: str,
    minimization: MinimizationResult,
    observed: ObservedRun,
    system: SystemVersion,
    *,
    description: str = "",
) -> RegressionCase:
    """Return the failure case of a minimized scenario.

    Args:
        name: Name of the case.
        minimization: The finished minimization.
        observed: A run of the minimized scenario with ``system``, made for this export.
        system: Version of the driving software that fails.
        description: What the case guards.

    Raises:
        ExportError: If the original failure was not reproduced, or ``system`` does not show
            the preserved failure on the minimized scenario.
    """
    if minimization.status is MinimizationStatus.NOT_REPRODUCED:
        raise ExportError("the original failure was not reproduced by the minimization")
    different = differences(minimization.criterion, observed)
    if different:
        raise ExportError(
            f"{system.name} does not show the minimized failure: {'; '.join(different)}"
        )
    return _case(
        name,
        minimization.minimized_scenario,
        observed,
        system,
        description=description,
        timing_tolerance_s=minimization.config.timing_tolerance_s,
        origin=RegressionOrigin(
            run_id=minimization.minimized_run.run_id,
            original_run_id=minimization.original.run_id,
            original_scenario_hash=minimization.original.scenario_hash,
            minimization_id=minimization.minimization_id,
        ),
    )


def nominal_case(
    name: str,
    scenario: ScenarioConfig,
    observed: ObservedRun,
    system: SystemVersion,
    *,
    description: str = "",
) -> RegressionCase:
    """Return the nominal case of a scenario that ``system`` passed in the run ``observed``.

    Raises:
        ExportError: If the run did not pass.
    """
    if observed.verdict is not Verdict.PASS or observed.result is None:
        raise ExportError(
            f"{system.name} does not pass this scenario; the verdict is {observed.verdict.value}"
        )
    return _case(
        name,
        scenario,
        observed,
        system,
        description=description,
        origin=RegressionOrigin(run_id=observed.result.metadata.run_id),
    )


def _case(
    name: str,
    scenario: ScenarioConfig,
    observed: ObservedRun,
    system: SystemVersion,
    *,
    description: str,
    origin: RegressionOrigin,
    timing_tolerance_s: float = 0.5,
) -> RegressionCase:
    assert observed.result is not None  # a judged run has a result
    metadata, signature = observed.result.metadata, observed.signature
    if metadata.scenario_hash != scenario.scenario_hash():
        raise ExportError("the run is not of the exported scenario")
    return RegressionCase(
        name=name,
        description=description,
        kind=RegressionCaseKind.NOMINAL if signature is None else RegressionCaseKind.FAILURE,
        scenario=scenario,
        scenario_hash=metadata.scenario_hash,
        seed=metadata.seed,
        recorded_system=system,
        relevant_requirement_ids=(
            tuple(r.requirement_id for r in scenario.safety_requirements)
            if signature is None
            else signature.violated_requirement_ids
        ),
        expected_signature=signature,
        timing_tolerance_s=timing_tolerance_s,
        simulator_name=metadata.backend_name,
        simulator_version=metadata.backend_version,
        autotrace_version=metadata.autotrace_version,
        origin=origin,
    )


def recorded_differences(case: RegressionCase, run: ObservedRun) -> tuple[str, ...]:
    """Return how ``run`` differs from the recorded behaviour of ``case``; empty if not."""
    if case.expected_signature is None:
        return () if run.verdict is Verdict.PASS else (f"the verdict is {run.verdict.value}",)
    return differences(criterion_of(case.expected_signature, case.timing_tolerance_s), run)


def save_case(case: RegressionCase, folder: Path) -> Path:
    """Write a case to ``<folder>/<name>.json`` and read it back.

    Raises:
        FileExistsError: If the file exists. A definition is replaced only on purpose.
    """
    path = folder / f"{case.name}.json"
    if path.exists():
        raise FileExistsError(f"{path} exists; delete it first to replace the case")
    folder.mkdir(parents=True, exist_ok=True)
    save_json(case, path)
    if load_json(path, RegressionCase) != case:
        raise ExportError(f"{path} does not hold the exported case")
    return path


def load_cases(folder: Path) -> tuple[RegressionCase, ...]:
    """Load every case below ``folder``, sorted by path.

    Raises:
        ValueError: If there is no case, a name is used twice, or a file has another name
            than its case.
    """
    paths = sorted(folder.rglob("*.json"))
    cases = tuple(load_json(path, RegressionCase) for path in paths)
    if not cases:
        raise ValueError(f"no regression cases in {folder}")
    for path, case in zip(paths, cases, strict=True):
        if path.stem != case.name:
            raise ValueError(f"{path} holds the case '{case.name}'")
    if len({case.name for case in cases}) != len(cases):
        raise ValueError("case names must be unique")
    return cases
