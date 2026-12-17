"""The deterministic safety oracle: metrics, requirement outcomes and the run verdict.

Verdict rules, in order:

1. If the run's records are inconsistent or its data cannot be judged (missing or
   non-finite values, too few samples, zero or irregular time steps), the verdict is
   ``invalid`` and no metric is reported.
2. If at least one requirement is violated, the verdict is ``fail``.
3. If some requirement is undetermined, or there is no requirement at all, the verdict
   is ``invalid``.
4. Otherwise every requirement is satisfied, and the verdict is ``pass``.

So missing or invalid values can make a run ``invalid`` but never ``pass``. Whether a
fault was injected plays no part: the oracle never sees a fault label.
"""

from collections.abc import Sequence

from autotrace_ai.ground_truth.evaluation import (
    RequirementStatus,
    SafetyEvaluation,
    SafetyMetricResult,
)
from autotrace_ai.ground_truth.reference import GroundTruthTrace, SignalTrace
from autotrace_ai.ground_truth.telemetry import TelemetryTable
from autotrace_ai.hashing import model_hash
from autotrace_ai.safety.metrics import compute_metrics
from autotrace_ai.safety.requirements import judge
from autotrace_ai.safety.series import SafetySeries, series_problems
from autotrace_ai.schemas.safety import (
    SafetyEvaluationConfig,
    SafetyRequirement,
    Verdict,
    metric_unit,
)
from autotrace_ai.schemas.scenario import ScenarioConfig
from autotrace_ai.schemas.telemetry import SimulationResult
from autotrace_ai.telemetry.recording import TelemetryConsistencyError, build_telemetry


def _sorted_requirements(
    requirements: Sequence[SafetyRequirement],
) -> tuple[tuple[SafetyRequirement, ...], list[str]]:
    ordered = tuple(sorted(requirements, key=lambda requirement: requirement.requirement_id))
    ids = [requirement.requirement_id for requirement in ordered]
    problems = [] if len(set(ids)) == len(ids) else ["requirement identifiers are not unique"]
    if not ordered:
        problems.append("there is no safety requirement to judge the run against")
    return ordered, problems


def _undetermined(requirement: SafetyRequirement, note: str) -> SafetyMetricResult:
    return SafetyMetricResult(
        requirement_id=requirement.requirement_id,
        metric=requirement.metric,
        status=RequirementStatus.UNDETERMINED,
        threshold=requirement.threshold,
        unit=metric_unit(requirement.metric),
        note=note[:300],
    )


class SafetyEvaluator:
    """Judges runs against safety requirements, from true kinematics only.

    Implements :class:`~autotrace_ai.interfaces.SafetyMetricEvaluator`. Uses no machine
    learning, no language model and no randomness, and never reads a fault label.

    Args:
        config: Oracle settings; ``SafetyEvaluationConfig()`` (``eval_v1``) if ``None``.
    """

    def __init__(self, config: SafetyEvaluationConfig | None = None) -> None:
        self._config = config or SafetyEvaluationConfig()
        self._config_hash = model_hash(self._config)

    @property
    def config(self) -> SafetyEvaluationConfig:
        """The oracle settings in use."""
        return self._config

    def invalid(
        self,
        run_id: str,
        scenario_hash: str,
        requirements: Sequence[SafetyRequirement],
        reasons: Sequence[str],
    ) -> SafetyEvaluation:
        """Return the evaluation of a run that cannot be judged at all.

        Use it when the simulation failed or the run's records are inconsistent.
        """
        ordered, requirement_problems = _sorted_requirements(requirements)
        all_reasons = (*reasons, *requirement_problems) or ("the run cannot be judged",)
        note = "not judged: " + "; ".join(all_reasons)
        return SafetyEvaluation(
            run_id=run_id,
            scenario_hash=scenario_hash,
            config_name=self._config.name,
            config_hash=self._config_hash,
            verdict=Verdict.INVALID,
            invalid_reasons=tuple(all_reasons),
            requirement_results=tuple(_undetermined(r, note) for r in ordered),
        )

    def evaluate(
        self, table: TelemetryTable, requirements: Sequence[SafetyRequirement]
    ) -> SafetyEvaluation:
        """Return the metrics, requirement outcomes and verdict of the run in ``table``."""
        series = SafetySeries.from_table(table)
        problems = series_problems(series)
        if problems:
            return self.invalid(table.run_id, table.scenario_hash, requirements, problems)
        ordered, requirement_problems = _sorted_requirements(requirements)
        metrics = compute_metrics(series, self._config)
        results = tuple(judge(r, series, metrics, self._config) for r in ordered)
        violation_times = [
            r.first_violation_time_s for r in results if r.first_violation_time_s is not None
        ]
        reasons = [
            f"{r.requirement_id} ({r.metric.value}) is undetermined: {r.note}"
            for r in results
            if r.status is RequirementStatus.UNDETERMINED
        ] + requirement_problems
        if violation_times:
            verdict = Verdict.FAIL
        elif reasons:
            verdict = Verdict.INVALID
        else:
            verdict = Verdict.PASS
        return SafetyEvaluation(
            run_id=table.run_id,
            scenario_hash=table.scenario_hash,
            config_name=self._config.name,
            config_hash=self._config_hash,
            verdict=verdict,
            invalid_reasons=tuple(reasons),
            metrics=metrics,
            requirement_results=results,
            first_violation_time_s=min(violation_times) if violation_times else None,
        )


def evaluate_run(
    scenario: ScenarioConfig,
    result: SimulationResult,
    trace: GroundTruthTrace,
    signals: SignalTrace | None = None,
    *,
    requirements: Sequence[SafetyRequirement] | None = None,
    config: SafetyEvaluationConfig | None = None,
) -> tuple[TelemetryTable | None, SafetyEvaluation]:
    """Record a run as a telemetry table and judge it.

    Args:
        scenario: The scenario that was run.
        result: The run's public record.
        trace: The run's true-state trace.
        signals: The run's signal trace, recorded in the table if given.
        requirements: Requirements to judge against; the scenario's own if ``None``.
        config: Oracle settings; the defaults if ``None``.

    Returns:
        The table, or ``None`` if the records are inconsistent, and the evaluation. An
        inconsistent run gets the verdict ``invalid``; this function does not raise for it.
    """
    evaluator = SafetyEvaluator(config)
    judged = scenario.safety_requirements if requirements is None else tuple(requirements)
    try:
        table = build_telemetry(scenario, result, trace, signals, config=evaluator.config)
    except TelemetryConsistencyError as exc:
        evaluation = evaluator.invalid(trace.run_id, scenario.scenario_hash(), judged, exc.problems)
        return None, evaluation
    return table, evaluator.evaluate(table, judged)
