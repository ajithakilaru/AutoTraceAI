"""Text of a regression report."""

from collections import Counter

from autotrace_ai.schemas.investigation import RunSummary
from autotrace_ai.schemas.regression import (
    RegressionCaseKind,
    RegressionOutcome,
    RegressionReport,
)

SCOPE_NOTE = (
    "This suite covers a few scripted scenarios in a simplified simulator. Passing it is not a "
    "safety validation of the controller."
)


def _run_text(run: RunSummary) -> str:
    if run.failure_mode is None:
        return run.verdict.value.upper()
    return (
        f"{run.verdict.value.upper()}: {run.failure_mode.value.replace('_', ' ')} "
        f"({', '.join(run.violated_requirement_ids)}) from {run.first_violation_time_s:.2f} s"
    )


def comparison_rows(report: RegressionReport) -> list[tuple[str, str, str, str, str]]:
    """Return case, baseline, candidate, outcome and acceptance of every comparison."""
    return [
        (
            c.case_name,
            f"{c.baseline_system.name}: {_run_text(c.baseline)}",
            f"{c.candidate_system.name}: {_run_text(c.candidate)}",
            c.outcome.value.replace("_", " "),
            "yes" if c.accepted else "NO",
        )
        for c in report.comparisons
    ]


def summary_lines(report: RegressionReport) -> list[str]:
    """Return the counts, with expected simulated failures kept apart from the result."""
    counts = Counter(c.outcome for c in report.comparisons)
    failures = [c for c in report.comparisons if c.case_kind is RegressionCaseKind.FAILURE]
    expected = [c for c in failures if c.recorded_behaviour_repeated is not None]
    lines = [", ".join(f"{o.value.replace('_', ' ')}: {counts[o]}" for o in RegressionOutcome)]
    if expected:
        repeated = sum(bool(c.recorded_behaviour_repeated) for c in expected)
        lines.append(
            f"expected simulated failures reproduced by the defective versions: {repeated} of "
            f"{len(expected)} (wanted, not test errors)"
        )
    accepted = sum(c.accepted for c in report.comparisons)
    lines.append(
        f"cases satisfied by the candidate: {accepted} of {len(report.comparisons)}, suite "
        + ("PASSED" if report.accepted else "NOT PASSED")
    )
    return lines


def render_report(report: RegressionReport) -> str:
    """Render the report as Markdown."""
    lines = [
        f"# Regression report {report.report_id}",
        "",
        *(f"- {line[0].upper()}{line[1:]}" for line in summary_lines(report)),
        f"- {report.simulations_used} simulations with {report.simulator_name} "
        f"{report.simulator_version}, autotrace-ai {report.autotrace_version}",
        "",
        "| Case | Baseline | Candidate | Outcome | Satisfied |",
        "|---|---|---|---|---|",
        *(f"| {' | '.join(row)} |" for row in comparison_rows(report)),
        "",
    ]
    problems = [(c.case_name, p) for c in report.comparisons for p in c.problems]
    if problems:
        lines += ["## Problems", "", *(f"- `{name}`: {text}" for name, text in problems), ""]
    lines += [
        "## Reading this report",
        "",
        "- A simulated safety failure of a defective baseline is expected. It shows that the "
        "case still detects the defect.",
        "- Both versions run the same scenario, seed and requirements.",
        f"- {SCOPE_NOTE}",
        "",
    ]
    return "\n".join(lines)
