"""The public Markdown report of an investigation.

Formatting only: every status and number comes from the validated
:class:`~autotrace_ai.schemas.investigation.InvestigationResult`.
"""

from typing import Final

from autotrace_ai.schemas.dataset import CounterfactualExperiment, FindingStatus
from autotrace_ai.schemas.intervention import EnvironmentChange, ExperimentPurpose
from autotrace_ai.schemas.investigation import (
    Conclusion,
    Hypothesis,
    HypothesisKind,
    InvestigationResult,
    InvestigationTermination,
    RunSummary,
)

STATUS_LABEL: Final = {
    FindingStatus.HYPOTHESIS: "HYPOTHESIS",
    FindingStatus.SUPPORTED_CONTRIBUTING_FACTOR: "SUPPORTED",
    FindingStatus.NOT_SUPPORTED: "NOT_SUPPORTED",
    FindingStatus.INCONCLUSIVE: "INCONCLUSIVE",
}

_CONCLUSIONS: Final = {
    Conclusion.ONE_SUPPORTED_FACTOR: "One component is a supported contributing factor.",
    Conclusion.MULTIPLE_SUPPORTED_FACTORS: "Several components are supported contributing "
    "factors. The result is ambiguous between them.",
    Conclusion.JOINT_FACTORS: "No single repair removes the failure, but repairing two "
    "components together does. Both are supported as joint contributing factors.",
    Conclusion.SCENARIO_DIFFICULTY: "The failure remains with every component nominal. No "
    "component malfunction is needed to explain it.",
    Conclusion.INCONCLUSIVE: "The evidence does not settle the question.",
}
_TERMINATIONS: Final = {
    InvestigationTermination.ALL_TESTED: "every planned test was run",
    InvestigationTermination.BUDGET_EXHAUSTED: "the simulation budget was used up",
    InvestigationTermination.SUPPORT_FOUND: "a repair removed the failure",
    InvestigationTermination.REPRODUCTION_FAILED: "the original failure was not reproduced",
    InvestigationTermination.TOO_MANY_UNUSABLE_RUNS: "too many runs could not be judged",
    InvestigationTermination.STOPPED_BY_CALLER: "it was stopped with tests left",
}


def conclusion_text(result: InvestigationResult) -> str:
    """Return the overall conclusion in words."""
    return _CONCLUSIONS[result.conclusion]


def _subject(hypothesis: Hypothesis) -> str:
    if hypothesis.kind is HypothesisKind.SCENARIO_DIFFICULTY:
        return "scenario difficulty"
    return " + ".join(component.value for component in hypothesis.components)


def finding_rows(result: InvestigationResult) -> list[tuple[str, str, str, str]]:
    """Return ``(hypothesis id, subject, status, explanation)`` per finding."""
    return [
        (h.hypothesis_id, _subject(h), STATUS_LABEL[f.status], f.explanation)
        for h, f in zip(result.hypotheses, result.findings, strict=True)
    ]


def _number(value: float | None, unit: str) -> str:
    return "-" if value is None else f"{value:.2f} {unit}"


def _change(change: EnvironmentChange) -> str:
    if change.gap_increase_m is not None:
        return f"initial gaps +{change.gap_increase_m:g} m"
    return f"braking rates x{change.braking_scale:g}"


def experiment_label(experiment: CounterfactualExperiment) -> str:
    """Return what an experiment changed, in a few words."""
    if experiment.purpose is ExperimentPurpose.REPRODUCTION:
        return "nothing (reproduction)"
    if experiment.environment_change is not None:
        return f"environment: {_change(experiment.environment_change)}"
    return "repair " + ", ".join(c.value for c in experiment.intervention.restore_nominal)


def _outcome_cells(run: RunSummary) -> str:
    violated = ", ".join(run.violated_requirement_ids) or "-"
    mode = "-" if run.failure_mode is None else run.failure_mode.value
    return (
        f"{run.verdict.value.upper()} | {mode} | {violated} | "
        f"{_number(run.collision_time_s, 's')} | {_number(run.min_observed_distance_m, 'm')} | "
        f"{_number(run.min_perceived_ttc_s, 's')} | "
        f"{_number(run.peak_deceleration_mps2, 'm/s²')} | {_number(run.first_aeb_time_s, 's')}"
    )


def render_report(result: InvestigationResult) -> str:
    """Render the report as Markdown."""
    config, original = result.config, result.original
    evidence = {e.experiment_id: e for e in result.evidence}
    strategy = config.strategy.value
    if strategy == "random":
        strategy += f" (seed {config.strategy_seed})"
    lines = [
        f"# Counterfactual investigation {result.investigation_id}",
        "",
        f"**{conclusion_text(result)}**",
        "",
        "A supported factor is one whose repair removes this failure, in this simulator and "
        "this scenario. It is not proof of a sole root cause.",
        "",
        f"- Original run: `{original.run_id}`, verdict {original.verdict.value.upper()}, "
        f"violated {', '.join(original.violated_requirement_ids)}",
        f"- Scenario hash: `{original.scenario_hash}`, seed {original.seed}",
        "- Reproduced bit for bit: " + ("yes" if result.reproduced else "**no**"),
        f"- Strategy: {strategy}; {result.simulations_used} of at most "
        f"{config.max_simulations} simulations; stopped because "
        f"{_TERMINATIONS[result.termination]}",
        "",
        "## Findings",
        "",
        "| Hypothesis | About | Status | Why |",
        "|---|---|---|---|",
        *(f"| {' | '.join(row)} |" for row in finding_rows(result)),
        "",
        "## What the evidence leaves open",
        "",
        *(f"- {note}" for note in result.ambiguities or ("Nothing beyond the limits below.",)),
        "",
        "## Runs",
        "",
        "Distances and times-to-collision are what the vehicle *observed*, which a sensing "
        "malfunction distorts.",
        "",
        "| Run | Changed | Tests | Effect on the failure | Verdict | Failure mode | Violated | "
        "Collision | Min observed gap | Min perceived TTC | Peak deceleration | First AEB |",
        "|---|---|---|---|---|---|---|---|---|---|---|---|",
        f"| `{original.run_id}` | original | - | - | {_outcome_cells(original)} |",
    ]
    for experiment in result.experiments:
        run_id = experiment.counterfactual_run_id
        label = experiment_label(experiment) + (" (re-used)" if experiment.reused_run else "")
        item = evidence.get(experiment.experiment_id)
        if item is None:
            effect = "identical" if result.reproduced else "different"
            lines.append(f"| `{run_id}` | {label} | - | {effect} |" + " - |" * 8)
            continue
        tests = (
            item.hypothesis_id
            if item.purpose is ExperimentPurpose.COMPONENT_REPAIR
            else "context only"
        )
        effect = item.effect.value.replace("_", " ")
        if item.first_telemetry_difference_time_s is not None:
            effect += f" (telemetry differs from {item.first_telemetry_difference_time_s:.2f} s)"
        lines.append(
            f"| `{run_id}` | {label} | {tests} | {effect} | {_outcome_cells(item.counterfactual)} |"
        )
    lines += [
        "",
        "Every run above is a child of the original run. Component repairs keep the scenario, "
        "its initial conditions, traffic script, controller and seed.",
        "",
        "## Claims tested and the telemetry behind them",
        "",
        "Each claim was stated before it was tested. It is not a conclusion; the status says "
        "what the runs showed.",
        "",
        "| Hypothesis | Claim tested | Status | Suspicion before testing | "
        "Indicators (value / threshold) |",
        "|---|---|---|---:|---|",
    ]
    for hypothesis, finding in zip(result.hypotheses, result.findings, strict=True):
        indicators = "; ".join(
            f"{i.name}: {_number(i.value, i.unit)} / {i.threshold:g} {i.unit}"
            + (" (suspicious)" if i.suspicious else "")
            for i in hypothesis.indicators
        )
        lines.append(
            f"| {hypothesis.hypothesis_id} | {hypothesis.statement} | "
            f"{STATUS_LABEL[finding.status]} | "
            f"{hypothesis.suspicion:.2f} | {indicators or '-'} |"
        )
    lines += [
        "",
        "Suspicion orders the tests and is not a probability.",
        "",
        "## Limits",
        "",
        "- One deterministic scenario was tested. Nothing is claimed about others.",
        "- A repair makes a component ideal. It does not say what was wrong with it.",
        "- Failing by a hair and failing badly count the same: the rule uses the oracle's "
        "verdict, whose thresholds are project-specific research assumptions.",
        "- The controller is simulation-only.",
        "",
    ]
    return "\n".join(lines)
