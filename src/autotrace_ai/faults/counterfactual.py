"""The execution side of counterfactual investigations.

:class:`HiddenRunSimulator` implements the blind protocol
:class:`~autotrace_ai.interfaces.blind.CounterfactualSimulator`. It holds the hidden setup
of the original run and answers every request with public data only. It also keeps the
oracle's evaluations, which contain true distances and speeds, for the operator to look at
after the investigation. The engine is typed against the protocol and never sees them.
"""

from collections.abc import Callable, Collection, Mapping
from datetime import UTC, datetime
from pathlib import Path
from typing import Final

from autotrace_ai.counterfactual.engine import InvestigationOutcome, investigate
from autotrace_ai.counterfactual.report import experiment_label, render_report
from autotrace_ai.faults.composite import CompositeFaultInjector
from autotrace_ai.ground_truth.evaluation import SafetyEvaluation
from autotrace_ai.ground_truth.investigation import HiddenSetup, InvestigationGroundTruth
from autotrace_ai.ground_truth.reference import WorldState
from autotrace_ai.interfaces.execution import SimulationBackend
from autotrace_ai.safety.evaluator import SafetyEvaluator, evaluate_run
from autotrace_ai.safety.report import markdown_table
from autotrace_ai.safety.signature import failure_signature
from autotrace_ai.scenarios.feasibility import ScenarioFeasibilityError, require_feasible
from autotrace_ai.schemas.dataset import ExecutionStatus, Investigation
from autotrace_ai.schemas.intervention import Intervention
from autotrace_ai.schemas.investigation import (
    InvestigationConfig,
    InvestigationResult,
    ObservedRun,
)
from autotrace_ai.schemas.io import load_json, save_json
from autotrace_ai.schemas.safety import Verdict
from autotrace_ai.schemas.scenario import ScenarioConfig
from autotrace_ai.schemas.system import Pipeline, SystemVersion
from autotrace_ai.simulation.errors import SimulationError
from autotrace_ai.simulation.runner import run_scenario
from autotrace_ai.storage.layout import StoreLayout
from autotrace_ai.storage.private import GroundTruthStore
from autotrace_ai.storage.public import PublicRun, PublicStore
from autotrace_ai.systems.pipeline import build_system
from autotrace_ai.telemetry.metadata import experiment_metadata, simulation_result

RESULT_FILE: Final = "investigation.json"
REPORT_FILE: Final = "report.md"
OPERATOR_FILE: Final = "investigation.json"
OPERATOR_REPORT_FILE: Final = "safety_comparison.md"

_BASIC: Final = SystemVersion(name="basic", pipeline=Pipeline.BASIC)


class HiddenRunSimulator:
    """Runs counterfactuals of one hidden setup and returns public records.

    Each run gets a fresh controller, sensor and injector, so nothing carries over.

    Args:
        setup: The hidden setup.
        backend: Simulator adapter, owned and closed by the caller.
        on_state: Called with every true state, for the operator's view of a run.
    """

    def __init__(
        self,
        setup: HiddenSetup,
        backend: SimulationBackend,
        on_state: Callable[[WorldState], None] | None = None,
    ) -> None:
        self._on_state = on_state
        self._setup = setup
        self._backend = backend
        self._evaluations: dict[str, SafetyEvaluation] = {}

    def run(
        self, scenario: ScenarioConfig, intervention: Intervention, *, run_id: str
    ) -> ObservedRun:
        """Simulate, judge and return the public record of one run."""
        setup = self._setup
        requirements = (
            scenario.safety_requirements
            if setup.requirement_set is None
            else setup.requirement_set.requirements
        )
        restored = Intervention(
            restore_nominal=tuple(
                {*setup.intervention.restore_nominal, *intervention.restore_nominal}
            )
        )
        controller, observation_processor = build_system(setup.system or _BASIC)
        injector = CompositeFaultInjector(setup.faults[1:])
        injector.reset(setup.faults[0], scenario, restored)
        try:
            require_feasible(scenario)
            # A shortened scenario could end before a late fault starts to act.
            if any(f.activation_time_s >= scenario.simulation.duration_s for f in setup.faults):
                raise SimulationError("the scenario is too short for the setup")
            outcome = run_scenario(
                scenario,
                self._backend,
                controller,
                observation_processor,
                run_id=run_id,
                fault_injector=injector,
                on_state=self._on_state,
            )
        except (ScenarioFeasibilityError, SimulationError) as exc:
            kind = "not feasible" if isinstance(exc, ScenarioFeasibilityError) else "failed"
            error = f"simulation {kind}: {exc}"[:500]
            self._evaluations[run_id] = SafetyEvaluator(setup.oracle).invalid(
                run_id, scenario.scenario_hash(), requirements, [error]
            )
            return ObservedRun(result=None, verdict=Verdict.INVALID, error=error)
        metadata = experiment_metadata(
            scenario,
            run_id=run_id,
            backend_name=self._backend.name,
            backend_version=self._backend.version,
        )
        result = simulation_result(outcome, metadata)
        table, evaluation = evaluate_run(
            scenario,
            result,
            outcome.trace,
            outcome.signals,
            requirements=requirements,
            config=setup.oracle,
        )
        self._evaluations[run_id] = evaluation
        return ObservedRun(
            result=result,
            verdict=evaluation.verdict,
            signature=None if table is None else failure_signature(evaluation, table, result),
        )

    def evaluation(self, run_id: str) -> SafetyEvaluation:
        """Return the oracle's evaluation of a run. For the operator, not the engine.

        Raises:
            KeyError: If the run was not made by this simulator.
        """
        return self._evaluations[run_id]


def stored_run(store: Path, run_id: str) -> tuple[HiddenSetup, ObservedRun, SafetyEvaluation]:
    """Load a run of an experiment store for investigation. The store is opened read-only.

    Raises:
        KeyError: If the run is not recorded.
        ValueError: If the store records no recipe to take the oracle settings from.
    """
    with (
        PublicStore(store, read_only=True) as public,
        GroundTruthStore(store, read_only=True) as private,
    ):
        row = public.run_row(run_id)
        label = private.load_label(run_id)
        recipe = next(
            (c for c in map(private.dataset_config, private.dataset_names()) if c is not None), None
        )
        if recipe is None:
            raise ValueError(f"{store} records no dataset recipe, so the oracle is unknown")
        setup = HiddenSetup(
            scenario=public.load_scenario(row["scenario_hash"]),
            faults=(label.fault,),
            intervention=label.intervention,
            requirement_set=recipe.requirement_set,  # equal for every dataset of a store
            oracle=recipe.oracle,
        )
        original = ObservedRun(
            result=public.load_result(run_id),
            verdict=Verdict(row["verdict"]),
            signature=public.load_signature(run_id),
            error=str(row["error"])[:500],
        )
        return setup, original, private.load_evaluation(run_id)


def observe_original(
    setup: HiddenSetup, backend: SimulationBackend, *, run_id: str = "original"
) -> tuple[ObservedRun, SafetyEvaluation]:
    """Simulate the original run of a hidden setup and return it with its evaluation."""
    simulator = HiddenRunSimulator(setup, backend)
    return simulator.run(setup.scenario, Intervention(), run_id=run_id), simulator.evaluation(
        run_id
    )


def run_investigation(
    setup: HiddenSetup,
    backend: SimulationBackend,
    config: InvestigationConfig,
    *,
    original: tuple[ObservedRun, SafetyEvaluation] | None = None,
    created_at_utc: datetime | None = None,
    only: Collection[str] | None = None,
) -> tuple[InvestigationOutcome, ObservedRun, InvestigationGroundTruth]:
    """Investigate a hidden setup and return the outcome, the original and the hidden record.

    Args:
        setup: The hidden setup. Only its scenario reaches the engine.
        backend: Simulator adapter, owned and closed by the caller.
        config: Settings of the investigation.
        original: A stored original run with its evaluation; simulated now if ``None``.
        created_at_utc: Start of the investigation; now if ``None``.
        only: Hypotheses to test; all if ``None``.

    Raises:
        NotAFailureError: If the original run did not fail.
    """
    simulator = HiddenRunSimulator(setup, backend)
    observed, evaluation = observe_original(setup, backend) if original is None else original
    outcome = investigate(
        setup.scenario,
        observed,
        simulator,
        config,
        created_at_utc=created_at_utc or datetime.now(UTC),
        only=only,
    )
    hidden = InvestigationGroundTruth(
        investigation_id=outcome.result.investigation_id,
        setup=setup,
        evaluations=(evaluation, *(simulator.evaluation(run_id) for run_id in outcome.runs)),
    )
    return outcome, observed, hidden


def safety_comparison(result: InvestigationResult, hidden: InvestigationGroundTruth) -> str:
    """Return a Markdown table of the oracle's true metrics, original run first."""
    labels = {result.original.run_id: "original"}
    for experiment in result.experiments:
        if experiment.counterfactual_run_id is not None and not experiment.reused_run:
            labels[experiment.counterfactual_run_id] = experiment_label(experiment)
    table = markdown_table([(labels[e.run_id], e) for e in hidden.evaluations])
    return table.replace("|jerk|", "jerk")  # the bars would split the column


def _operator_report(result: InvestigationResult, hidden: InvestigationGroundTruth) -> str:
    return "\n".join(
        [
            f"# Safety metrics of investigation {result.investigation_id}",
            "",
            "**Ground truth: for the operator, not for diagnosis.** The metrics come from true "
            "kinematics. The investigation used only the verdicts and failure signatures "
            "derived from them; this table was added after it had finished.",
            "",
            safety_comparison(result, hidden),
            "",
        ]
    )


def investigation_dir(output: Path, result: InvestigationResult) -> Path:
    """Return the folder of an investigation below ``output``."""
    return output / result.investigation_id


def write_runs(
    root: Path,
    setup: HiddenSetup,
    runs: Mapping[str, ObservedRun],
    scenarios: Mapping[str, ScenarioConfig],
    interventions: Mapping[str, Intervention] | None = None,
) -> None:
    """Write runs, the original first, to the public half of a store below ``root``."""
    repairs = interventions or {}
    original = next(iter(runs.values()))
    assert original.result is not None  # only failed, executed runs are looked into
    with PublicStore(root) as public:
        public.ensure_settings(setup.oracle, setup.requirement_set)
        for run_id, run in runs.items():
            scenario = scenarios[run_id]
            public.put_scenario(scenario)
            if run.result is None:
                metadata = experiment_metadata(
                    scenario,
                    run_id=run_id,
                    backend_name=original.result.metadata.backend_name,
                    backend_version=original.result.metadata.backend_version,
                )
            else:
                metadata = run.result.metadata
            public.put_run(
                PublicRun(
                    metadata=metadata,
                    scenario=scenario,
                    intervention=repairs.get(run_id, Intervention()),
                    execution_status=(
                        ExecutionStatus.SIMULATION_FAILED
                        if run.result is None
                        else ExecutionStatus.COMPLETED
                    ),
                    verdict=run.verdict,
                    result=run.result,
                    error=run.error,
                ),
                None if run.result is None else public.write_telemetry(run.result),
            )
            if run.signature is not None:
                public.put_signature(run.signature)


def save_investigation(
    output: Path,
    outcome: InvestigationOutcome,
    original: ObservedRun,
    hidden: InvestigationGroundTruth,
) -> Path:
    """Write an investigation to its own folder, laid out like an experiment store.

    The public half gets the JSON record, the Markdown report, and the telemetry and catalog
    entries of the original (a copy) and every derived run. The ground-truth half gets the
    hidden setup and the true metrics. The store the original came from is not touched.
    """
    result = outcome.result
    root = investigation_dir(output, result)
    layout = StoreLayout(root)
    write_runs(
        root,
        hidden.setup,
        {result.original.run_id: original, **outcome.runs},
        {result.original.run_id: hidden.setup.scenario, **outcome.scenarios},
        {
            e.counterfactual_run_id: e.intervention
            for e in result.experiments
            if e.counterfactual_run_id is not None
        },
    )
    with PublicStore(root) as public:
        for experiment in result.experiments:
            public.put_counterfactual_experiment(experiment)
        for hypothesis, finding in zip(result.hypotheses, result.findings, strict=True):
            public.put_investigation(
                Investigation(
                    investigation_id=f"{result.investigation_id}-{hypothesis.hypothesis_id}",
                    target_run_id=result.original.run_id,
                    created_at_utc=result.created_at_utc,
                    hypothesis=hypothesis.statement,
                    finding_status=finding.status,
                )
            )
    layout.private_dir.mkdir(parents=True, exist_ok=True)
    save_json(hidden, layout.private_dir / OPERATOR_FILE)
    (layout.private_dir / OPERATOR_REPORT_FILE).write_text(
        _operator_report(result, hidden), encoding="utf-8", newline="\n"
    )
    (layout.public_dir / REPORT_FILE).write_text(
        render_report(result), encoding="utf-8", newline="\n"
    )
    save_json(result, layout.public_dir / RESULT_FILE)  # last: marks the folder complete
    return root


def load_investigation(root: Path) -> tuple[InvestigationResult, InvestigationGroundTruth]:
    """Load a saved investigation. Validation re-derives every status from the evidence."""
    layout = StoreLayout(root)
    return (
        load_json(layout.public_dir / RESULT_FILE, InvestigationResult),
        load_json(layout.private_dir / OPERATOR_FILE, InvestigationGroundTruth),
    )
