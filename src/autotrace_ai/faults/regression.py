"""The execution side of regression tests: running system versions and storing the result."""

from pathlib import Path
from typing import Final

from autotrace_ai.faults.counterfactual import HiddenRunSimulator, write_runs
from autotrace_ai.faults.minimization import load_minimization
from autotrace_ai.ground_truth.faults import FaultConfig, FaultType
from autotrace_ai.ground_truth.investigation import HiddenSetup
from autotrace_ai.interfaces.execution import SimulationBackend
from autotrace_ai.regression.cases import ExportError, case_from_minimization
from autotrace_ai.regression.report import render_report
from autotrace_ai.regression.runner import SuiteOutcome
from autotrace_ai.schemas.intervention import Intervention
from autotrace_ai.schemas.investigation import ObservedRun
from autotrace_ai.schemas.io import load_json, save_json
from autotrace_ai.schemas.regression import RegressionCase, RegressionReport
from autotrace_ai.schemas.scenario import ScenarioConfig
from autotrace_ai.schemas.system import SystemVersion
from autotrace_ai.storage.layout import StoreLayout

RESULT_FILE: Final = "regression.json"
REPORT_FILE: Final = "report.md"

_NO_FAULT: Final = FaultConfig(fault_type=FaultType.NOMINAL)


class BackendSystemRunner:
    """Runs system versions in a simulator, without any injected fault.

    Every run is judged on all requirements of its scenario with the standard oracle.
    """

    def __init__(self, backend: SimulationBackend) -> None:
        self._backend = backend

    @property
    def simulator_name(self) -> str:
        """Name of the simulator."""
        return self._backend.name

    @property
    def simulator_version(self) -> str:
        """Version of the simulator."""
        return self._backend.version

    def run(self, system: SystemVersion, scenario: ScenarioConfig, *, run_id: str) -> ObservedRun:
        """Simulate and judge ``scenario`` with a fresh instance of ``system``."""
        setup = HiddenSetup(scenario=scenario, faults=(_NO_FAULT,), system=system)
        return HiddenRunSimulator(setup, self._backend).run(scenario, Intervention(), run_id=run_id)


def export_minimization(
    folder: Path,
    name: str,
    backend: SimulationBackend,
    *,
    system: SystemVersion | None = None,
    description: str = "",
) -> RegressionCase:
    """Turn a stored minimization into a failure case, after running it once more.

    Args:
        folder: Folder of the minimization.
        name: Name of the case.
        backend: Simulator adapter, owned and closed by the caller.
        system: Version that must show the failure; the minimized one if ``None``.
        description: What the case guards.

    Raises:
        ExportError: If the failure came from an injected fault and no version is given, or
            the version does not show it.
    """
    result, hidden = load_minimization(folder)
    if system is None:
        system = hidden.setup.system
        if system is None or hidden.setup.faults != (_NO_FAULT,):
            raise ExportError(
                "the failure was not produced by a system version alone; name one with --system"
            )
    observed = BackendSystemRunner(backend).run(
        system, result.minimized_scenario, run_id=result.minimized_run.run_id
    )
    return case_from_minimization(name, result, observed, system, description=description)


def save_suite(output: Path, outcome: SuiteOutcome) -> Path:
    """Write a report to its own folder, laid out like an experiment store.

    The folder gets the structured result, the Markdown report and every run with telemetry.
    """
    root = output / outcome.report.report_id
    layout = StoreLayout(root)
    first = next(iter(outcome.scenarios.values()))
    if any(run.result is not None for run in outcome.runs.values()):
        # An executed run comes first, because it names the simulator for the others.
        order = sorted(outcome.runs, key=lambda r: outcome.runs[r].result is None)
        write_runs(
            root,
            HiddenSetup(scenario=first, faults=(_NO_FAULT,)),
            {run_id: outcome.runs[run_id] for run_id in order},
            outcome.scenarios,
        )
    layout.public_dir.mkdir(parents=True, exist_ok=True)
    (layout.public_dir / REPORT_FILE).write_text(
        render_report(outcome.report), encoding="utf-8", newline="\n"
    )
    save_json(outcome.report, layout.public_dir / RESULT_FILE)
    return root


def load_suite(root: Path) -> RegressionReport:
    """Load a stored report. Validation classifies every comparison again."""
    return load_json(StoreLayout(root).public_dir / RESULT_FILE, RegressionReport)
