"""The agent's tools: the only way it reads data or runs a simulation.

Each tool has a typed argument model, calls an existing engine and returns values as
:class:`~autotrace_ai.schemas.agent.EvidenceItem`, one per run and metric. No tool takes
code, a shell command, a query or a path. Nothing here can name a hidden fault: stored runs
are read through :class:`~autotrace_ai.storage.public.PublicStore`, and experiments go
through a simulator that keeps the hidden setup to itself.

The toolbox enforces the simulation budget and the approval of expensive calls itself, so
that no policy and no mistake in the graph can pass them.
"""

from collections.abc import Callable, Mapping
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Any, Final

from pydantic import Field, ValidationError, field_validator

from autotrace_ai.counterfactual.engine import (
    InvestigationOutcome,
    InvestigationSession,
    NotAFailureError,
    summarise,
)
from autotrace_ai.counterfactual.hypotheses import telemetry_indicators
from autotrace_ai.diagnosis.ranking import diagnoses_path
from autotrace_ai.interfaces.blind import CounterfactualSimulator, StoredRunSimulators
from autotrace_ai.minimization.engine import MinimizationOutcome, minimize
from autotrace_ai.ml.clustering import clustering_path, read_clustering_result
from autotrace_ai.schemas.agent import (
    EXPERIMENT_TOOLS,
    AgentConfig,
    EvidenceItem,
    HypothesisState,
    ToolCall,
    ToolName,
    ToolResult,
    ToolStatus,
)
from autotrace_ai.schemas.base import RunId, StrictModel, unit_of
from autotrace_ai.schemas.clustering import ClusteringFeatureSet, ClusteringMethod
from autotrace_ai.schemas.dataset import FindingStatus
from autotrace_ai.schemas.diagnosis import DiagnosisMethod, DiagnosisSet
from autotrace_ai.schemas.failure import FailureMode, SignatureEventKind
from autotrace_ai.schemas.intervention import Component, Intervention
from autotrace_ai.schemas.investigation import (
    InvestigationConfig,
    InvestigationTermination,
    ObservedRun,
    RunSummary,
)
from autotrace_ai.schemas.io import load_json
from autotrace_ai.schemas.minimization import MinimizationConfig
from autotrace_ai.schemas.regression import RegressionReport
from autotrace_ai.schemas.safety import Verdict
from autotrace_ai.schemas.scenario import ScenarioConfig, ScenarioType
from autotrace_ai.storage.layout import StoreLayout
from autotrace_ai.storage.public import SCENARIO_REQUIREMENTS, PublicStore

_ASCII_UNITS: Final = str.maketrans({"²": "^2", "³": "^3"})


class ListFailedRunsArguments(StrictModel):
    """Arguments of ``list_failed_runs``."""

    scenario_type: ScenarioType | None = None
    failure_mode: FailureMode | None = None
    limit: int = Field(default=10, ge=1, le=50)


class RunArguments(StrictModel):
    """Arguments of the tools that look at one run."""

    run_id: RunId


class CounterfactualArguments(StrictModel):
    """Arguments of ``run_counterfactual``: the components to restore to nominal."""

    run_id: RunId
    components: tuple[Component, ...] = Field(min_length=1, max_length=3)

    @field_validator("components")
    @classmethod
    def _sorted_and_unique(cls, value: tuple[Component, ...]) -> tuple[Component, ...]:
        if len(set(value)) != len(value):
            raise ValueError("each component at most once")
        return tuple(sorted(value))


class MinimizeArguments(StrictModel):
    """Arguments of ``minimize_scenario``."""

    run_id: RunId
    max_simulations: int = Field(ge=2, le=200)


class NoArguments(StrictModel):
    """For tools without arguments."""


ARGUMENTS: Final[Mapping[ToolName, type[StrictModel]]] = {
    ToolName.LIST_FAILED_RUNS: ListFailedRunsArguments,
    ToolName.GET_RUN_DETAILS: RunArguments,
    ToolName.GET_TELEMETRY_SUMMARY: RunArguments,
    ToolName.GET_SAFETY_METRICS: RunArguments,
    ToolName.GET_FAILURE_CLUSTER: RunArguments,
    ToolName.RANK_HYPOTHESES: RunArguments,
    ToolName.RUN_COUNTERFACTUAL: CounterfactualArguments,
    ToolName.MINIMIZE_SCENARIO: MinimizeArguments,
    ToolName.GET_REGRESSION_RESULTS: NoArguments,
    ToolName.GENERATE_INVESTIGATION_REPORT: NoArguments,
}
"""Argument model of every tool."""

RUN_TOOLS: Final = frozenset(
    name for name, model in ARGUMENTS.items() if "run_id" in model.model_fields
)
"""Tools that look at one run."""


class UnavailableError(Exception):
    """The requested data does not exist."""


class RefusedError(Exception):
    """The call is not allowed."""


@dataclass(frozen=True)
class _StoredRun:
    scenario: ScenarioConfig
    observed: ObservedRun
    row: dict[str, Any]
    datasets: tuple[str, ...]
    own_requirements: bool


@dataclass
class _Answer:
    """What a tool hands back to :meth:`Toolbox.call`."""

    message: str = ""
    evidence: list[EvidenceItem] = field(default_factory=list)
    extra: dict[str, Any] = field(default_factory=dict)


def _items(
    run_id: str, source: ToolName, values: Mapping[str, Any], units: Mapping[str, str] | None = None
) -> list[EvidenceItem]:
    """Return an item per value that is known; a missing value is no evidence."""
    items = []
    for metric, value in values.items():
        if value is None or value in ((), ""):
            continue
        if isinstance(value, bool):
            value = "yes" if value else "no"
        elif isinstance(value, tuple):
            value = ", ".join(value)
        elif not isinstance(value, (int, float)):
            value = str(value)
        unit = (units or {}).get(metric)
        if unit is None and not isinstance(value, str):
            suffix = unit_of(metric)
            unit = None if suffix is None else suffix.translate(_ASCII_UNITS)
        items.append(
            EvidenceItem(run_id=run_id, metric=metric, value=value, unit=unit, source=source)
        )
    return items


def _outcome(summary: RunSummary) -> dict[str, Any]:
    """Return the oracle's verdict and the public telemetry figures of a run."""
    return summary.model_dump(exclude={"run_id", "scenario_hash", "seed", "telemetry_digest"})


class Toolbox:
    """Runs tool calls for one agent investigation.

    Args:
        store: Root of the experiment store with the recorded runs. Opened read-only, and
            only its public half.
        simulators: Makes counterfactual simulators for stored runs.
        config: Limits.
        regression_dir: Folder with the results of ``autotrace-ai regression run``.
        created_at_utc: Start of the investigation, recorded in the engines' results.
    """

    def __init__(
        self,
        store: Path,
        simulators: StoredRunSimulators,
        config: AgentConfig,
        *,
        regression_dir: Path,
        created_at_utc: datetime,
    ) -> None:
        self.config = config
        self._store = store
        self._simulators = simulators
        self._regression_dir = regression_dir
        self._created_at_utc = created_at_utc
        self._sessions: dict[str, InvestigationSession] = {}
        self._simulated = 0
        self.minimizations: dict[str, MinimizationOutcome] = {}
        self._tools: dict[ToolName, Callable[[Any], _Answer]] = {
            ToolName.LIST_FAILED_RUNS: self._list_failed_runs,
            ToolName.GET_RUN_DETAILS: self._run_details,
            ToolName.GET_TELEMETRY_SUMMARY: self._telemetry_summary,
            ToolName.GET_SAFETY_METRICS: self._safety_metrics,
            ToolName.GET_FAILURE_CLUSTER: self._failure_cluster,
            ToolName.RANK_HYPOTHESES: self._rank_hypotheses,
            ToolName.RUN_COUNTERFACTUAL: self._run_counterfactual,
            ToolName.MINIMIZE_SCENARIO: self._minimize_scenario,
            ToolName.GET_REGRESSION_RESULTS: self._regression_results,
        }

    # Budget and approval.

    @property
    def simulations_used(self) -> int:
        """Simulations run so far."""
        return self._simulated

    @property
    def remaining(self) -> int:
        """Simulations left in the budget."""
        return self.config.max_simulations - self.simulations_used

    def cost_of(self, call: ToolCall) -> int:
        """Return the most simulations a call may use.

        Raises:
            pydantic.ValidationError: If the arguments are invalid.
        """
        arguments = ARGUMENTS[call.tool].model_validate(call.arguments)
        if isinstance(arguments, MinimizeArguments):
            return arguments.max_simulations
        if isinstance(arguments, CounterfactualArguments):
            session = self._sessions.get(arguments.run_id)
            return 1 if session is not None and session.reproduced is not None else 2
        return 0

    def approval_reason(self, call: ToolCall, *, total_approved: bool = False) -> str | None:
        """Return why a call needs approval, or ``None`` if it does not.

        Args:
            call: A call with valid arguments.
            total_approved: Whether going beyond ``approval_total`` was approved already.
        """
        cost = self.cost_of(call)
        if cost > self.config.approval_per_call:
            return (
                f"up to {cost} simulations in one call; more than "
                f"{self.config.approval_per_call} need approval"
            )
        if (
            cost
            and not total_approved
            and self.simulations_used + cost > self.config.approval_total
        ):
            return f"the investigation would go beyond {self.config.approval_total} simulations"
        return None

    def count_simulation(self) -> None:
        """Take one simulation from the budget.

        Raises:
            RefusedError: If there is none left.
        """
        if self.remaining < 1:
            raise RefusedError("the simulation budget is used up")
        self._simulated += 1

    def simulator_for(self, run_id: str) -> CounterfactualSimulator:
        """Return the simulator of a stored run, not counted."""
        return self._simulators.simulator_for(run_id)

    # Dispatch.

    def call(self, call: ToolCall, *, approved: bool = False) -> ToolResult:
        """Run a tool call. Every failure becomes a result, none escapes.

        Args:
            call: The request, from any policy.
            approved: Whether a person approved this call.
        """
        before = self.simulations_used
        status, answer = ToolStatus.OK, _Answer()
        try:
            arguments = ARGUMENTS[call.tool].model_validate(call.arguments)
        except ValidationError as exc:
            first = exc.errors()[0]
            where = ".".join(str(part) for part in first["loc"]) or "arguments"
            message = f"invalid arguments: {where}: {first['msg']}"[:600]
            return ToolResult(call=call, status=ToolStatus.ERROR, message=message)
        try:
            if call.tool in EXPERIMENT_TOOLS:
                self._admit(call, approved)
            tool = self._tools.get(call.tool)
            if tool is None:
                raise RefusedError("the report is written by the workflow when it ends")
            answer = tool(arguments)
        except RefusedError as exc:
            status, answer = ToolStatus.REFUSED, _Answer(str(exc))
        except UnavailableError as exc:
            status, answer = ToolStatus.UNAVAILABLE, _Answer(str(exc))
        except NotAFailureError as exc:
            status, answer = ToolStatus.UNAVAILABLE, _Answer(str(exc)[:600])
        except KeyError:
            status, answer = ToolStatus.ERROR, _Answer("no such run in the store")
        except Exception as exc:
            # A tool must never end the investigation without a report. The text of an
            # unexpected error can hold local paths or hidden settings, so only its kind is
            # passed on.
            status, answer = ToolStatus.ERROR, _Answer(f"the tool failed ({type(exc).__name__})")
        return ToolResult(
            call=call,
            status=status,
            message=answer.message,
            evidence=tuple(answer.evidence),
            simulations_used=self.simulations_used - before,
            **answer.extra,
        )

    def _admit(self, call: ToolCall, approved: bool) -> None:
        cost = self.cost_of(call)
        if cost > self.remaining:
            raise RefusedError(
                f"the budget has {self.remaining} simulations left, the call may use {cost}"
            )
        if not approved and cost > self.config.approval_per_call:
            raise RefusedError(f"a call of up to {cost} simulations needs approval")

    # Reading recorded data.

    def _load(self, run_id: str) -> _StoredRun:
        with PublicStore(self._store, read_only=True) as store:
            row = store.run_row(run_id)
            return _StoredRun(
                scenario=store.load_scenario(row["scenario_hash"]),
                observed=ObservedRun(
                    result=store.load_result(run_id),
                    verdict=Verdict(row["verdict"]),
                    signature=store.load_signature(run_id),
                    error=str(row["error"])[:500],
                ),
                row=row,
                datasets=tuple(store.datasets_of(run_id)),
                own_requirements=store.settings().get("requirement_set_hash")
                in (None, SCENARIO_REQUIREMENTS),
            )

    def _list_failed_runs(self, arguments: ListFailedRunsArguments) -> _Answer:
        with PublicStore(self._store, read_only=True) as store:
            signatures = store.failed_runs(
                scenario_type=arguments.scenario_type, failure_mode=arguments.failure_mode
            )
        if not signatures:
            raise UnavailableError("no recorded run failed in this way")
        signatures.sort(
            key=lambda s: (s.failure_mode.severity_rank, s.first_violation_time_s, s.run_id)
        )
        shown = signatures[: arguments.limit]
        answer = _Answer(
            f"{len(signatures)} failed runs, {len(shown)} listed, most severe and earliest first",
            extra={"run_ids": tuple(s.run_id for s in shown)},
        )
        for signature in shown:
            answer.evidence += _items(
                signature.run_id,
                ToolName.LIST_FAILED_RUNS,
                {
                    "scenario_type": signature.scenario_type,
                    "failure_mode": signature.failure_mode,
                    "violated_requirement_ids": signature.violated_requirement_ids,
                    "first_violation_time_s": signature.first_violation_time_s,
                },
            )
        return answer

    def _run_details(self, arguments: RunArguments) -> _Answer:
        run = self._load(arguments.run_id)
        scenario = run.scenario
        values = {
            "scenario_type": scenario.scenario_type,
            "scenario_hash": run.row["scenario_hash"],
            "seed": run.row["seed"],
            "duration_s": scenario.simulation.duration_s,
            "traffic_vehicles": len(scenario.actors),
            "scripted_events": len(scenario.events),
            "controller": run.row["controller_name"],
            "execution_status": run.row["execution_status"],
            "termination_reason": run.row["termination_reason"],
            "verdict": run.row["verdict"],
            "simulator": f"{run.row['simulator_name']} {run.row['simulator_version']}",
            "autotrace_version": run.row["autotrace_version"],
            "datasets": run.datasets,
        }
        return _Answer(evidence=_items(arguments.run_id, ToolName.GET_RUN_DETAILS, values))

    def _safety_metrics(self, arguments: RunArguments) -> _Answer:
        run = self._load(arguments.run_id)
        values = _outcome(summarise(arguments.run_id, run.observed))
        units: dict[str, str] = {}
        if run.own_requirements:
            for requirement in run.scenario.safety_requirements:
                name = f"{requirement.requirement_id}.{requirement.metric.value}.limit"
                values[name] = requirement.threshold or "no collision allowed"
                if requirement.unit is not None:
                    units[name] = requirement.unit.value
        return _Answer(
            "The verdict and the violations are the safety oracle's. Distances and times to "
            "collision are the observed ones; true values are not available here.",
            _items(arguments.run_id, ToolName.GET_SAFETY_METRICS, values, units),
        )

    def _telemetry_summary(self, arguments: RunArguments) -> _Answer:
        run = self._load(arguments.run_id)
        result, signature = run.observed.result, run.observed.signature
        if result is None:
            raise UnavailableError("the simulation failed, so there is no telemetry")
        speeds = [s.ego.speed_mps for s in result.samples]
        values: dict[str, Any] = {
            "samples": len(result.samples),
            "recorded_time_s": result.samples[-1].time_s,
            "initial_speed_mps": speeds[0],
            "max_speed_mps": max(speeds),
            "final_speed_mps": speeds[-1],
        }
        units: dict[str, str] = {}
        period = run.scenario.simulation.control_period_s
        for indicators in telemetry_indicators(result, period).values():
            for indicator in indicators:
                values[indicator.name] = indicator.value
                values[f"{indicator.name}.threshold"] = indicator.threshold
                units[indicator.name] = units[f"{indicator.name}.threshold"] = indicator.unit
        if signature is not None:
            values["affected_actor_id"] = signature.affected_actor_id
            values["ego_speed_at_violation_mps"] = signature.ego_speed_at_violation_mps
            kinds = (SignatureEventKind.AEB_ACTIVATED, SignatureEventKind.COLLISION)
            for kind in kinds:
                times = [e.time_s for e in signature.event_pattern if e.kind is kind]
                values[f"first_{kind.value}_time_s"] = times[0] if times else None
        return _Answer(
            evidence=_items(arguments.run_id, ToolName.GET_TELEMETRY_SUMMARY, values, units)
        )

    def _failure_cluster(self, arguments: RunArguments) -> _Answer:
        run = self._load(arguments.run_id)
        values: dict[str, Any] = {}
        for dataset in run.datasets:
            for method in ClusteringMethod:
                path = clustering_path(
                    self._store, dataset, ClusteringFeatureSet.RESTRICTED, method
                )
                if not path.is_file():
                    continue
                clustering = read_clustering_result(path)
                own = [a for a in clustering.assignments if a.run_id == arguments.run_id]
                if not own:
                    continue
                name = f"cluster.{dataset}.{method.value}"
                values[f"{name}.id"] = own[0].cluster_id
                values[f"{name}.is_noise"] = own[0].noise
                profile = next(p for p in clustering.profiles if p.cluster_id == own[0].cluster_id)
                values[f"{name}.runs"] = profile.run_count
                values[f"{name}.representative_run_id"] = profile.representative_run_id
        if not values:
            raise UnavailableError("no stored clustering contains this run")
        return _Answer(
            "Clusters group runs with similar public features. They do not name a mechanism.",
            _items(arguments.run_id, ToolName.GET_FAILURE_CLUSTER, values),
        )

    def _regression_results(self, _: NoArguments) -> _Answer:
        reports = [
            load_json(path, RegressionReport)
            for path in sorted(self._regression_dir.glob("*/public/regression.json"))
        ]
        if not reports:
            raise UnavailableError("no regression results are stored; run the suite first")
        report = max(reports, key=lambda r: (r.created_at_utc, r.report_id))
        source = ToolName.GET_REGRESSION_RESULTS
        accepted = sum(c.accepted for c in report.comparisons)
        answer = _Answer(
            "The latest stored suite. It covers a few scripted scenarios and is no safety "
            "validation.",
            _items(
                report.report_id,
                source,
                {
                    "cases": len(report.comparisons),
                    "cases_satisfied": accepted,
                    "suite_satisfied": report.accepted,
                },
            ),
        )
        for comparison in report.comparisons:
            answer.evidence += _items(
                comparison.candidate.run_id,
                source,
                {
                    "case": comparison.case_name,
                    "baseline_version": comparison.baseline_system.name,
                    "candidate_version": comparison.candidate_system.name,
                    "outcome": comparison.outcome,
                    **_outcome(comparison.candidate),
                },
            )
        return answer

    # Hypotheses and experiments.

    def session(self, run_id: str) -> InvestigationSession:
        """Return the counterfactual investigation of a run, started on first use."""
        if run_id not in self._sessions:
            run = self._load(run_id)
            self._sessions[run_id] = InvestigationSession(
                run.scenario,
                run.observed,
                _CountingSimulator(self, run_id),
                InvestigationConfig(
                    max_simulations=max(1, min(100, self.remaining)), test_pairs=True
                ),
                created_at_utc=self._created_at_utc,
            )
        return self._sessions[run_id]

    @staticmethod
    def _states(session: InvestigationSession) -> tuple[HypothesisState, ...]:
        session.pending()  # adds the pairs once they are worth testing
        return tuple(
            HypothesisState(
                hypothesis=hypothesis,
                status=finding.status if finding.tested else FindingStatus.HYPOTHESIS,
                run_ids=finding.run_ids,
            )
            for hypothesis, finding in zip(session.hypotheses, session.findings(), strict=True)
        )

    def _rank_hypotheses(self, arguments: RunArguments) -> _Answer:
        session = self.session(arguments.run_id)
        values: dict[str, Any] = {}
        units: dict[str, str] = {}
        for hypothesis in session.hypotheses:
            values[f"{hypothesis.hypothesis_id}.suspicion"] = hypothesis.suspicion
            for indicator in hypothesis.indicators:
                values[indicator.name] = indicator.value
                units[indicator.name] = indicator.unit
        for dataset in self._load(arguments.run_id).datasets:
            for method in DiagnosisMethod:
                path = diagnoses_path(self._store, dataset, method)
                if not path.is_file():
                    continue
                for diagnosis in load_json(path, DiagnosisSet).diagnoses:
                    if diagnosis.run_id == arguments.run_id:
                        for ranked in diagnosis.hypotheses:
                            name = f"{method.value}.{ranked.mechanism.value}.score"
                            values[name] = ranked.score
        return _Answer(
            "Suspicions and scores order the tests. They are neither probabilities nor "
            "evidence for a mechanism.",
            _items(arguments.run_id, ToolName.RANK_HYPOTHESES, values, units),
            {"hypotheses": self._states(session)},
        )

    def _run_counterfactual(self, arguments: CounterfactualArguments) -> _Answer:
        session = self.session(arguments.run_id)
        if not session.reproduce():
            raise UnavailableError(
                "the recorded failure did not repeat bit for bit, so nothing can be tested"
            )
        if session.too_many_unusable_runs:
            raise UnavailableError("too many runs could not be executed or judged")
        hypothesis = next(
            (
                h
                for h in session.pending()
                if h.test_intervention().restore_nominal == arguments.components
            ),
            None,
        )
        if hypothesis is None:
            raise RefusedError(
                "this repair was already tested, or it is a pair and single repairs come first"
            )
        known = len(session.hypotheses)
        evidence = session.test(hypothesis)
        run = evidence.counterfactual
        states = self._states(session)
        added = {f"{h.hypothesis_id}.suspicion": h.suspicion for h in session.hypotheses[known:]}
        values = {
            "restored_components": arguments.components,
            "effect_on_failure": evidence.effect,
            "resolved_requirement_ids": evidence.resolved_requirement_ids,
            "introduced_requirement_ids": evidence.introduced_requirement_ids,
            **_outcome(run),
        }
        return _Answer(
            f"tested {hypothesis.hypothesis_id}",
            _items(run.run_id, ToolName.RUN_COUNTERFACTUAL, values)
            + _items(arguments.run_id, ToolName.RUN_COUNTERFACTUAL, added),
            {
                "run_ids": (run.run_id,),
                "hypotheses": states,
                "effect": evidence.effect,
            },
        )

    def _minimize_scenario(self, arguments: MinimizeArguments) -> _Answer:
        run = self._load(arguments.run_id)
        outcome = minimize(
            run.scenario,
            run.observed,
            _CountingSimulator(self, arguments.run_id),
            MinimizationConfig(max_simulations=arguments.max_simulations),
            created_at_utc=self._created_at_utc,
        )
        result = outcome.result
        self.minimizations[arguments.run_id] = outcome
        before, after = result.original_complexity, result.minimized_complexity
        values = {
            "minimization_status": result.status,
            "original_complexity": before.total,
            "minimized_complexity": after.total,
            "original_traffic_vehicles": len(result.original_scenario.actors),
            "minimized_traffic_vehicles": len(result.minimized_scenario.actors),
            "minimized_scenario_hash": result.minimized_scenario.scenario_hash(),
            **_outcome(result.minimized_run),
        }
        run_id = result.minimized_run.run_id
        return _Answer(
            "No status claims a globally smallest scenario.",
            _items(run_id, ToolName.MINIMIZE_SCENARIO, values),
            {"run_ids": (run_id,)},
        )

    def investigation(self, run_id: str) -> InvestigationOutcome | None:
        """Return the counterfactual engine's record of a run, if anything was simulated."""
        session = self._sessions.get(run_id)
        if session is None or session.reproduced is None:
            return None
        if not session.reproduced:
            termination = InvestigationTermination.REPRODUCTION_FAILED
        elif session.too_many_unusable_runs:
            termination = InvestigationTermination.TOO_MANY_UNUSABLE_RUNS
        elif not session.pending():
            termination = InvestigationTermination.ALL_TESTED
        elif self.remaining < 1:
            termination = InvestigationTermination.BUDGET_EXHAUSTED
        else:
            termination = InvestigationTermination.STOPPED_BY_CALLER
        return session.outcome(termination)

    def store_exists(self) -> bool:
        """Return whether the store has a public catalog."""
        return StoreLayout(self._store).public_catalog.is_file()


class _CountingSimulator:
    """Passes requests on to a run's simulator, within the budget of the toolbox.

    Counting here, and not from the engines' results, also covers an engine that fails.
    """

    def __init__(self, toolbox: Toolbox, run_id: str) -> None:
        self._toolbox = toolbox
        self._run_id = run_id
        self._simulator: CounterfactualSimulator | None = None

    def run(
        self, scenario: ScenarioConfig, intervention: Intervention, *, run_id: str
    ) -> ObservedRun:
        """Simulate, and count it.

        Raises:
            RefusedError: If the budget is used up.
        """
        if self._simulator is None:
            self._simulator = self._toolbox.simulator_for(self._run_id)
        self._toolbox.count_simulation()
        return self._simulator.run(scenario, intervention, run_id=run_id)
