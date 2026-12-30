"""The execution side of scenario minimizations.

It hands the blind engine a simulator that carries the hidden defect of the original run, and
stores the outcome. The defect, the controller, the requirements and the oracle settings are
the same in every candidate run.
"""

from datetime import UTC, datetime
from pathlib import Path
from typing import Final

from autotrace_ai.faults.counterfactual import HiddenRunSimulator, observe_original, write_runs
from autotrace_ai.ground_truth.evaluation import SafetyEvaluation
from autotrace_ai.ground_truth.investigation import HiddenSetup
from autotrace_ai.ground_truth.minimization import MinimizationGroundTruth
from autotrace_ai.interfaces.execution import SimulationBackend
from autotrace_ai.minimization.engine import MinimizationOutcome, minimize
from autotrace_ai.minimization.report import render_report
from autotrace_ai.schemas.investigation import ObservedRun
from autotrace_ai.schemas.io import load_json, save_json
from autotrace_ai.schemas.minimization import MinimizationConfig, MinimizationResult
from autotrace_ai.schemas.scenario import ScenarioConfig
from autotrace_ai.storage.layout import StoreLayout

RESULT_FILE: Final = "minimization.json"
SCENARIO_FILE: Final = "minimized_scenario.json"
REPORT_FILE: Final = "report.md"


def run_minimization(
    setup: HiddenSetup,
    backend: SimulationBackend,
    config: MinimizationConfig,
    *,
    original: tuple[ObservedRun, SafetyEvaluation] | None = None,
    created_at_utc: datetime | None = None,
) -> tuple[MinimizationOutcome, ObservedRun, MinimizationGroundTruth]:
    """Minimize a hidden setup's scenario; return the outcome, the original and the hidden part.

    Args:
        setup: The hidden setup. Only its scenario reaches the engine.
        backend: Simulator adapter, owned and closed by the caller.
        config: Settings of the minimization.
        original: A stored original run with its evaluation; simulated now if ``None``.
        created_at_utc: Start of the minimization; now if ``None``.

    Raises:
        NotAFailureError: If the original run did not fail.
    """
    simulator = HiddenRunSimulator(setup, backend)
    observed, evaluation = observe_original(setup, backend) if original is None else original
    outcome = minimize(
        setup.scenario,
        observed,
        simulator,
        config,
        created_at_utc=created_at_utc or datetime.now(UTC),
    )
    hidden = MinimizationGroundTruth(
        minimization_id=outcome.result.minimization_id,
        setup=setup,
        evaluations=(evaluation, *(simulator.evaluation(run_id) for run_id in outcome.runs)),
    )
    return outcome, observed, hidden


def export_scenario(scenario: ScenarioConfig, path: Path) -> None:
    """Write a scenario file and read it back, so that only a valid, equal file is left.

    Raises:
        ValueError: If the file does not hold the same scenario.
    """
    path.parent.mkdir(parents=True, exist_ok=True)
    save_json(scenario, path)
    if load_json(path, ScenarioConfig) != scenario:
        raise ValueError(f"{path} does not hold the exported scenario")


def save_minimization(
    output: Path,
    outcome: MinimizationOutcome,
    original: ObservedRun,
    hidden: MinimizationGroundTruth,
) -> Path:
    """Write a minimization to its own folder, laid out like an experiment store.

    The public half gets the record, the report, the minimized scenario and every run. The
    ground-truth half gets the hidden setup and the true metrics.
    """
    result = outcome.result
    root = output / result.minimization_id
    layout = StoreLayout(root)
    write_runs(
        root,
        hidden.setup,
        {result.original.run_id: original, **outcome.runs},
        {result.original.run_id: hidden.setup.scenario, **outcome.scenarios},
    )
    layout.private_dir.mkdir(parents=True, exist_ok=True)
    save_json(hidden, layout.private_dir / RESULT_FILE)
    export_scenario(result.minimized_scenario, layout.public_dir / SCENARIO_FILE)
    (layout.public_dir / REPORT_FILE).write_text(
        render_report(result), encoding="utf-8", newline="\n"
    )
    save_json(result, layout.public_dir / RESULT_FILE)  # last: marks the folder complete
    return root


def load_minimization(root: Path) -> tuple[MinimizationResult, MinimizationGroundTruth]:
    """Load a saved minimization. Validation re-derives its claims from the attempts."""
    layout = StoreLayout(root)
    return (
        load_json(layout.public_dir / RESULT_FILE, MinimizationResult),
        load_json(layout.private_dir / RESULT_FILE, MinimizationGroundTruth),
    )
