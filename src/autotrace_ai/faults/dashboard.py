"""The execution side of the dashboard: runs experiments with the existing engines.

It implements :class:`~autotrace_ai.dashboard.services.Workbench`. Hidden setups stay in this
module and in the ``ground_truth`` halves it writes; the pages receive public records.
"""

import os
from collections.abc import Collection
from datetime import UTC, datetime
from pathlib import Path
from typing import Final

from autotrace_ai import __version__
from autotrace_ai.agents.settings import SettingsError, llm_settings
from autotrace_ai.counterfactual.engine import (
    InterventionIsolationError,
    NotAFailureError,
    investigation_id,
    summarise,
)
from autotrace_ai.dashboard.data import CATALOG_LOCK, Workspace
from autotrace_ai.dashboard.services import (
    Approver,
    LabRun,
    Progress,
    Replay,
    RequirementRow,
    VehicleTrack,
    WorkbenchError,
)
from autotrace_ai.faults.counterfactual import RESULT_FILE as INVESTIGATION_FILE
from autotrace_ai.faults.counterfactual import (
    HiddenRunSimulator,
    load_investigation,
    run_investigation,
    save_investigation,
    stored_run,
    write_runs,
)
from autotrace_ai.faults.minimization import RESULT_FILE as MINIMIZATION_FILE
from autotrace_ai.faults.minimization import (
    load_minimization,
    run_minimization,
    save_minimization,
)
from autotrace_ai.faults.regression import BackendSystemRunner, save_suite
from autotrace_ai.ground_truth.evaluation import SafetyEvaluation, SafetyMetricResult
from autotrace_ai.ground_truth.faults import FaultConfig, FaultType
from autotrace_ai.ground_truth.investigation import HiddenSetup
from autotrace_ai.ground_truth.reference import ActorState, GroundTruthTrace, WorldState
from autotrace_ai.hashing import sha256_hex
from autotrace_ai.minimization.engine import minimization_id
from autotrace_ai.regression.cases import load_cases
from autotrace_ai.regression.runner import run_suite
from autotrace_ai.safety.report import metric_lines
from autotrace_ai.schemas.agent import AgentRecord, PolicyKind
from autotrace_ai.schemas.base import EGO_ACTOR_ID
from autotrace_ai.schemas.intervention import Intervention
from autotrace_ai.schemas.investigation import InvestigationConfig, InvestigationResult, ObservedRun
from autotrace_ai.schemas.io import load_json, save_json
from autotrace_ai.schemas.minimization import MinimizationConfig, MinimizationResult
from autotrace_ai.schemas.regression import RegressionReport
from autotrace_ai.schemas.safety import Verdict
from autotrace_ai.schemas.scenario import ScenarioConfig
from autotrace_ai.schemas.system import SystemVersion
from autotrace_ai.schemas.telemetry import ControllerAction
from autotrace_ai.simulation.highway_env_backend import HighwayEnvBackend
from autotrace_ai.storage.layout import StoreLayout
from autotrace_ai.storage.public import PublicStore

_NO_FAULT: Final = FaultConfig(fault_type=FaultType.NOMINAL)
_SETUP, _EVALUATION, _TRACE = "setup.json", "evaluation.json", "trace.json"


class _ReportingBackend(HighwayEnvBackend):
    """Reports every simulation that is started."""

    def __init__(self, progress: Progress, total: int) -> None:
        super().__init__()
        self._progress = progress
        self._total = total
        self._started = 0

    def reset(self, scenario: ScenarioConfig) -> WorldState:
        """Start a run and report it."""
        self._started += 1
        text = f"Simulation {self._started}: {scenario.name}"
        self._progress(text, min(self._started - 1, self._total), self._total)
        return super().reset(scenario)

    def step(self, action: ControllerAction) -> WorldState:
        """Advance the run."""
        return super().step(action)


def _requirement_row(result: SafetyMetricResult) -> RequirementRow:
    unit = "" if result.unit is None else f" {result.unit.value}"
    sign = "≤" if result.metric.is_upper_limit else "≥"
    violated = result.first_violation_time_s
    return RequirementRow(
        requirement_id=result.requirement_id,
        metric=result.metric.value.replace("_", " "),
        limit="none allowed" if result.threshold is None else f"{sign} {result.threshold:g}{unit}",
        worst_value="-" if result.value is None else f"{result.value:.2f}{unit}",
        status=result.status.value,
        first_violation="-" if violated is None else f"{violated:.2f} s",
    )


def _replay(scenario: ScenarioConfig, trace: GroundTruthTrace) -> Replay:
    sizes = {EGO_ACTOR_ID: scenario.ego} | {a.actor_id: a.vehicle for a in scenario.actors}
    states: dict[str, list[ActorState]] = {name: [] for name in sizes}
    for world in trace.samples:
        for state in (world.ego, *world.actors):
            states[state.actor_id].append(state)
    return Replay(
        times_s=tuple(world.time_s for world in trace.samples),
        tracks={
            name: VehicleTrack(
                length_m=sizes[name].length_m,
                width_m=sizes[name].width_m,
                x_m=tuple(s.position_m for s in track),
                y_m=tuple(s.lateral_position_m for s in track),
                heading_rad=tuple(s.heading_rad for s in track),
                speed_mps=tuple(s.speed_mps for s in track),
            )
            for name, track in states.items()
        },
        lane_count=scenario.lane_count,
        lane_width_m=scenario.lane_width_m,
        collision_time_s=trace.samples[-1].time_s if trace.samples[-1].collision else None,
    )


class LocalWorkbench:
    """Runs the dashboard's experiments on this machine."""

    def __init__(self, workspace: Workspace) -> None:
        self._workspace = workspace

    # Laboratory runs.

    def _lab_dir(self, run_id: str) -> Path:
        return StoreLayout(self._workspace.lab_dir).private_dir / "lab" / run_id

    def simulate(
        self, scenario: ScenarioConfig, system: SystemVersion, progress: Progress
    ) -> LabRun:
        """Run a scenario with a version of the driving software and judge it."""
        steps = round(scenario.simulation.duration_s / scenario.simulation.control_period_s)
        with HighwayEnvBackend() as backend:
            identity = (scenario.scenario_hash(), system.system_hash(), backend.name)
            run_id = "lab-" + sha256_hex(":".join((*identity, backend.version, __version__)))[:16]
            folder = self._lab_dir(run_id)
            if (folder / _TRACE).is_file():
                return self._load_lab_run(run_id, reused=True)
            states: list[WorldState] = []

            def record(world: WorldState) -> None:
                states.append(world)
                progress("Simulating", world.step_index, steps)

            setup = HiddenSetup(scenario=scenario, faults=(_NO_FAULT,), system=system)
            simulator = HiddenRunSimulator(setup, backend, on_state=record)
            observed = simulator.run(scenario, Intervention(), run_id=run_id)
        if observed.result is None:
            raise WorkbenchError(observed.error or "The simulation gave no result.")
        progress("Storing the run", steps, steps)
        with CATALOG_LOCK:
            write_runs(self._workspace.lab_dir, setup, {run_id: observed}, {run_id: scenario})
        folder.mkdir(parents=True, exist_ok=True)
        save_json(setup, folder / _SETUP)
        save_json(simulator.evaluation(run_id), folder / _EVALUATION)
        save_json(GroundTruthTrace(run_id=run_id, samples=tuple(states)), folder / _TRACE)
        return self._load_lab_run(run_id, reused=False)

    def _load_lab_run(self, run_id: str, *, reused: bool) -> LabRun:
        folder = self._lab_dir(run_id)
        if not (folder / _TRACE).is_file():
            raise WorkbenchError(f"{run_id} is not a stored laboratory run.")
        setup, observed, evaluation = self._load(self._workspace.lab_dir, run_id)
        trace = load_json(folder / _TRACE, GroundTruthTrace)
        assert setup.system is not None  # always stored by simulate
        return LabRun(
            run_id=run_id,
            scenario=setup.scenario,
            system=setup.system,
            observed=observed,
            metrics=() if evaluation.metrics is None else tuple(metric_lines(evaluation.metrics)),
            requirements=tuple(_requirement_row(r) for r in evaluation.requirement_results),
            invalid_reasons=evaluation.invalid_reasons,
            replay=_replay(setup.scenario, trace),
            reused=reused,
        )

    def lab_run(self, run_id: str) -> LabRun:
        """Load a stored laboratory run."""
        return self._load_lab_run(run_id, reused=True)

    # Runs to look into.

    def _load(self, store: Path, run_id: str) -> tuple[HiddenSetup, ObservedRun, SafetyEvaluation]:
        """Return a stored run with its hidden setup."""
        with CATALOG_LOCK:
            if store != self._workspace.lab_dir:
                return stored_run(store, run_id)
            folder = self._lab_dir(run_id)
            with PublicStore(store, read_only=True) as public:
                observed = ObservedRun(
                    result=public.load_result(run_id),
                    verdict=Verdict(public.run_row(run_id)["verdict"]),
                    signature=public.load_signature(run_id),
                )
        return (
            load_json(folder / _SETUP, HiddenSetup),
            observed,
            load_json(folder / _EVALUATION, SafetyEvaluation),
        )

    def _failed_run(
        self, store: Path, run_id: str
    ) -> tuple[HiddenSetup, ObservedRun, SafetyEvaluation]:
        try:
            setup, observed, evaluation = self._load(store, run_id)
        except KeyError:
            raise WorkbenchError(f"The store holds no run {run_id}.") from None
        if observed.verdict is not Verdict.FAIL or observed.result is None:
            raise WorkbenchError(
                f"Only failed runs can be looked into. The verdict of {run_id} is "
                f"{observed.verdict.value.upper()}."
            )
        return setup, observed, evaluation

    def investigate(
        self,
        store: Path,
        run_id: str,
        config: InvestigationConfig,
        hypothesis_ids: Collection[str] | None,
        progress: Progress,
    ) -> InvestigationResult:
        """Test hypotheses about a failed run: the named ones, or all in ranked order."""
        setup, observed, evaluation = self._failed_run(store, run_id)
        output = self._workspace.investigations_dir
        if hypothesis_ids is not None:
            # The identifier covers run and settings only, so a selection gets its own folder.
            output = output / f"selected-{'-'.join(sorted(hypothesis_ids))}"
        root = output / investigation_id(summarise(run_id, observed), config)
        if (StoreLayout(root).public_dir / INVESTIGATION_FILE).is_file():
            stored, hidden = load_investigation(root)
            if hidden.setup == setup:
                return stored
        planned = 4 if hypothesis_ids is None else len(hypothesis_ids)
        total = min(config.max_simulations, planned + 1)
        try:
            with _ReportingBackend(progress, total) as backend:
                outcome, original, hidden = run_investigation(
                    setup, backend, config, original=(observed, evaluation), only=hypothesis_ids
                )
        except (NotAFailureError, InterventionIsolationError) as exc:
            raise WorkbenchError(str(exc)) from exc
        save_investigation(output, outcome, original, hidden)
        return outcome.result

    def minimize(
        self, store: Path, run_id: str, config: MinimizationConfig, progress: Progress
    ) -> MinimizationResult:
        """Shrink the scenario of a failed run while its failure is preserved."""
        setup, observed, evaluation = self._failed_run(store, run_id)
        output = self._workspace.minimizations_dir
        root = output / minimization_id(summarise(run_id, observed), config)
        if (StoreLayout(root).public_dir / MINIMIZATION_FILE).is_file():
            stored, hidden = load_minimization(root)
            if hidden.setup == setup:
                return stored
        try:
            with _ReportingBackend(progress, config.max_simulations) as backend:
                outcome, original, hidden = run_minimization(
                    setup, backend, config, original=(observed, evaluation)
                )
        except (NotAFailureError, InterventionIsolationError) as exc:
            raise WorkbenchError(str(exc)) from exc
        save_minimization(output, outcome, original, hidden)
        return outcome.result

    def run_regression(
        self, candidate: SystemVersion, baseline: SystemVersion | None, progress: Progress
    ) -> RegressionReport:
        """Compare two versions on every regression case."""
        try:
            cases = load_cases(self._workspace.cases_dir)
        except ValueError as exc:
            raise WorkbenchError(f"The regression cases cannot be read: {exc}") from exc
        with _ReportingBackend(progress, 2 * len(cases)) as backend:
            outcome = run_suite(
                cases,
                candidate,
                BackendSystemRunner(backend),
                created_at_utc=datetime.now(UTC),
                baseline=baseline,
            )
        save_suite(self._workspace.regression_dir, outcome)
        return outcome.report

    # The agent.

    def language_model_problem(self) -> str | None:
        """Return why no language model can be used, or ``None`` if one is configured."""
        try:
            llm_settings(os.environ)
        except SettingsError as exc:
            return str(exc)
        return None

    def ask(
        self,
        store: Path,
        request: str,
        policy: PolicyKind,
        max_simulations: int,
        progress: Progress,
        approve: Approver,
    ) -> AgentRecord:
        """Let the investigation agent answer a request."""
        # Imported here because the agent's libraries take several seconds to load.
        progress("Loading the agent", 0, max_simulations)
        from autotrace_ai.faults.dashboard_agent import answer

        return answer(
            store,
            request,
            policy,
            max_simulations,
            progress,
            approve,
            load=self._load,
            regression_dir=self._workspace.regression_dir,
            output=self._workspace.agent_dir,
        )
