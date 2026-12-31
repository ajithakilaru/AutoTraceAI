"""The execution side of agent investigations.

It gives the blind agent simulators that carry the hidden setup of stored runs, and stores
the outcome. The agent never receives the setup.
"""

from collections.abc import Callable, Mapping
from datetime import datetime
from pathlib import Path
from typing import Final

from autotrace_ai.agents.evaluation import (
    EvaluationQuestion,
    QuestionScore,
    question_config,
    score_question,
    second_reading,
)
from autotrace_ai.agents.graph import InvestigationWorkflow
from autotrace_ai.agents.policy import AgentPolicy
from autotrace_ai.agents.report import render_report
from autotrace_ai.agents.tools import Toolbox
from autotrace_ai.faults.counterfactual import HiddenRunSimulator, save_investigation, stored_run
from autotrace_ai.faults.minimization import export_scenario
from autotrace_ai.ground_truth.evaluation import SafetyEvaluation
from autotrace_ai.ground_truth.investigation import HiddenSetup, InvestigationGroundTruth
from autotrace_ai.interfaces.execution import SimulationBackend
from autotrace_ai.schemas.agent import AgentConfig, AgentRecord
from autotrace_ai.schemas.investigation import ObservedRun
from autotrace_ai.schemas.io import save_json
from autotrace_ai.storage.layout import StoreLayout

RunLoader = Callable[[Path, str], tuple[HiddenSetup, ObservedRun, SafetyEvaluation]]

RECORD_FILE: Final = "agent_record.json"
REPORT_FILE: Final = "report.md"


class HiddenStoreSimulators:
    """Counterfactual simulators for the runs of a store. The store is opened read-only.

    Args:
        store: Root of the store.
        backend: Simulator adapter, owned and closed by the caller.
        load: Looks up a run of the store with its hidden setup.
    """

    def __init__(
        self, store: Path, backend: SimulationBackend, load: RunLoader = stored_run
    ) -> None:
        self._load = load
        self._store = store
        self._backend = backend
        self._runs: dict[str, tuple[HiddenSetup, ObservedRun, SafetyEvaluation]] = {}
        self._simulators: dict[str, HiddenRunSimulator] = {}

    def simulator_for(self, run_id: str) -> HiddenRunSimulator:
        """Return the simulator of a stored run; the same one on every call.

        Raises:
            KeyError: If the run is not recorded.
        """
        if run_id not in self._simulators:
            self._runs[run_id] = self._load(self._store, run_id)
            self._simulators[run_id] = HiddenRunSimulator(self._runs[run_id][0], self._backend)
        return self._simulators[run_id]

    def originals(self) -> Mapping[str, tuple[HiddenSetup, ObservedRun, SafetyEvaluation]]:
        """Return the hidden records of the runs that were simulated. For the operator."""
        return dict(self._runs)


def save_agent_investigation(
    output: Path, record: AgentRecord, toolbox: Toolbox, simulators: HiddenStoreSimulators
) -> Path:
    """Write an agent investigation to its own folder and return it.

    The public half gets the record, the report and any minimized scenario. If something was
    tested, the counterfactual engine's own record goes to ``counterfactual/``, laid out like
    the result of ``autotrace-ai investigate``, with its ground truth kept apart.
    """
    root = output / record.record_id
    public = StoreLayout(root).public_dir
    public.mkdir(parents=True, exist_ok=True)
    for run_id, (setup, original, evaluation) in simulators.originals().items():
        outcome = toolbox.investigation(run_id)
        if outcome is None:
            continue
        simulator = simulators.simulator_for(run_id)
        hidden = InvestigationGroundTruth(
            investigation_id=outcome.result.investigation_id,
            setup=setup,
            evaluations=(evaluation, *(simulator.evaluation(r) for r in outcome.runs)),
        )
        save_investigation(root / "counterfactual", outcome, original, hidden)
    for minimization in toolbox.minimizations.values():
        result = minimization.result
        export_scenario(
            result.minimized_scenario, public / f"{result.minimization_id}_scenario.json"
        )
        save_json(result, public / f"{result.minimization_id}.json")
    (public / REPORT_FILE).write_text(render_report(record), encoding="utf-8", newline="\n")
    save_json(record, public / RECORD_FILE)  # last: marks the folder complete
    return root


def evaluate_question(
    question: EvaluationQuestion,
    policy: AgentPolicy,
    store: Path,
    backend: SimulationBackend,
    base: AgentConfig,
    regression_dir: Path,
    *,
    created_at_utc: datetime,
) -> QuestionScore:
    """Let the agent answer one evaluation question and score the record.

    Args:
        question: The question and what is expected.
        policy: Makes the choices.
        store: Store with the recorded runs.
        backend: Simulator adapter, owned by the caller.
        base: Limits, apart from the question's own budget.
        regression_dir: Folder with regression results.
        created_at_utc: Recorded as the start.
    """
    config = question_config(question, base)

    def toolbox() -> Toolbox:
        return Toolbox(
            store,
            HiddenStoreSimulators(store, backend),
            config,
            regression_dir=regression_dir,
            created_at_utc=created_at_utc,
        )

    used = toolbox()
    workflow = InvestigationWorkflow(used, policy, lambda _: question.approve)
    record = workflow.run(question.request, created_at_utc=created_at_utc)
    return score_question(question, record, second_reading(record, toolbox(), used))
