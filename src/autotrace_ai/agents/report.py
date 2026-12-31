"""The Markdown report of an agent investigation. Formatting only.

Every statement and value comes from the validated :class:`AgentRecord`.
"""

from typing import Final

from autotrace_ai.schemas.agent import (
    EXPERIMENT_TOOLS,
    AgentFinding,
    AgentRecord,
    ClaimKind,
    EvidenceItem,
    InvestigationStatus,
)

SCOPE_NOTE: Final = (
    "Findings hold for this scenario in a simplified simulator. A supported contributing "
    "factor is not a sole root cause, and nothing here says that a driving system is safe."
)
_SECTIONS: Final = (
    (ClaimKind.OBSERVATION, "Observations", "Recorded facts. They say nothing about why."),
    (
        ClaimKind.SUPPORTED_CONTRIBUTING_FACTOR,
        "Supported contributing factors",
        "Restoring them to nominal removed the failure in a counterfactual simulation. For "
        "scenario difficulty: the failure stayed with every component nominal.",
    ),
    (ClaimKind.NOT_SUPPORTED, "Not supported", "Tested, and the runs speak against them."),
    (ClaimKind.INCONCLUSIVE, "Inconclusive evidence", "Tested, and the runs do not settle it."),
    (
        ClaimKind.CANDIDATE_HYPOTHESIS,
        "Candidate hypotheses",
        "Not tested. Nothing is known about them.",
    ),
)
STATUS_TEXT: Final = {
    InvestigationStatus.IN_PROGRESS: "in progress",
    InvestigationStatus.COMPLETED: "completed",
    InvestigationStatus.INSUFFICIENT_EVIDENCE: "stopped: the evidence is not sufficient",
    InvestigationStatus.BUDGET_EXHAUSTED: "stopped: the simulation budget is used up",
    InvestigationStatus.ITERATION_LIMIT: "stopped: the iteration limit is reached",
    InvestigationStatus.APPROVAL_DENIED: "ended without an experiment that was not approved",
    InvestigationStatus.PROVIDER_FAILED: "stopped: the language model failed",
    InvestigationStatus.REFUSED: "refused",
}


def value_text(item: EvidenceItem) -> str:
    """Return a value with its unit."""
    if isinstance(item.value, str):
        text = item.value
    elif item.unit is None and item.value.is_integer():
        text = str(int(item.value))
    else:
        text = f"{item.value:.4g}"
    return f"{text} {item.unit}" if item.unit else text


def _finding_lines(finding: AgentFinding) -> list[str]:
    name = f"**{finding.hypothesis_id}** " if finding.hypothesis_id else ""
    refs = ", ".join(f"`{r.run_id}` {r.metric}" for r in finding.evidence)
    return [f"- {name}{finding.statement}", f"  Evidence: {refs}"]


def render_report(record: AgentRecord) -> str:
    """Return the report of an investigation."""
    policy = record.policy.value
    if record.usage is not None:
        cost = "not reported" if record.usage.cost_usd is None else f"{record.usage.cost_usd:.4f}"
        policy += f" ({record.usage.model}, {record.usage.calls} calls, USD {cost})"
    lines = [
        f"# Agent investigation {record.record_id}",
        "",
        "Request:",
        "",
        *(f"> {line}" for line in record.request.splitlines()),
        "",
        f"- Status: **{STATUS_TEXT[record.status]}**",
        f"- Goal: {record.interpretation.goal.value}",
        f"- Run: {'none' if record.selected_run_id is None else f'`{record.selected_run_id}`'}",
        f"- Choices made by: {policy}",
        f"- Simulations: {record.simulations_used} of at most {record.config.max_simulations}; "
        f"passes: {record.iterations} of at most {record.config.max_iterations}",
        "",
    ]
    for kind, title, explanation in _SECTIONS:
        own = [f for f in record.findings if f.kind is kind]
        lines += [f"## {title}", ""]
        if own:
            lines += [explanation, ""]
            for finding in own:
                lines += _finding_lines(finding)
        else:
            lines.append("None.")
        lines.append("")
    experiments = [r for r in record.tool_results if r.call.tool in EXPERIMENT_TOOLS]
    if experiments:
        lines += [
            "## Experiments",
            "",
            "| Tool | Restored to nominal | Run | Result | Simulations |",
            "|---|---|---|---|---:|",
        ]
        for result in experiments:
            components = result.call.arguments.get("components")
            restored = ", ".join(map(str, components)) if isinstance(components, list) else "-"
            outcome = result.effect.value if result.effect else result.status.value
            runs = ", ".join(f"`{r}`" for r in result.run_ids) or "-"
            lines.append(
                f"| {result.call.tool.value} | {restored} | {runs} | {outcome} | "
                f"{result.simulations_used} |"
            )
        lines.append("")
    if record.approvals:
        lines += ["## Approvals", ""]
        lines += [
            f"- {a.request.call.tool.value}, up to {a.request.max_simulations} simulations: "
            f"{'approved' if a.approved else 'denied'}. Reason to ask: {a.request.reason}."
            for a in record.approvals
        ]
        lines.append("")
    lines += ["## Tool calls", "", "| # | Tool | Status | Note |", "|---:|---|---|---|"]
    lines += [
        f"| {n} | {r.call.tool.value} | {r.status.value} | {r.message.replace('|', '/')} |"
        for n, r in enumerate(record.tool_results, start=1)
    ]
    cited = {(ref.run_id, ref.metric) for f in record.findings for ref in f.evidence}
    items = {(i.run_id, i.metric): i for i in record.evidence if (i.run_id, i.metric) in cited}
    if items:
        lines += [
            "",
            "## Cited evidence",
            "",
            "| Run | Metric | Value | Tool |",
            "|---|---|---|---|",
        ]
        lines += [
            f"| `{i.run_id}` | {i.metric} | {value_text(i)} | {i.source.value} |"
            for i in items.values()
        ]
    if record.notices:
        lines += ["", "## Notices", "", *(f"- {notice}" for notice in record.notices)]
    lines += ["", "## Limits", "", SCOPE_NOTE, ""]
    return "\n".join(lines)
