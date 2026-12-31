"""Page: compare versions of the driving software on the regression cases."""

import pandas as pd
import streamlit as st

from autotrace_ai.dashboard import data, ui
from autotrace_ai.regression.cases import load_cases
from autotrace_ai.regression.report import SCOPE_NOTE, summary_lines
from autotrace_ai.schemas.io import to_json
from autotrace_ai.schemas.regression import RegressionOutcome

RECORDED = "Version recorded with each case"
OUTCOMES = {
    RegressionOutcome.FIXED_FAILURE: ":green-badge[:material/build_circle: Fixed failure]",
    RegressionOutcome.UNCHANGED_PASS: ":green-badge[:material/check_circle: Unchanged pass]",
    RegressionOutcome.PERSISTENT_FAILURE: ":orange-badge[:material/repeat: Persistent failure]",
    RegressionOutcome.NEW_REGRESSION: ":red-badge[:material/trending_down: New regression]",
    RegressionOutcome.INVALID_COMPARISON: ":gray-badge[:material/help: Invalid comparison]",
}

ui.header(
    "Regression Testing",
    "Run every regression case with two versions of the driving software and compare the verdicts.",
)
context = ui.context()
workspace = context.workspace
versions = {v.name: v for v in data.systems(workspace)}
try:
    cases = load_cases(workspace.cases_dir)
except ValueError as exc:
    st.error(str(exc), title="The regression cases cannot be read", icon=":material/error:")
    st.stop()
with st.container(border=True):
    left, right = st.columns(2)
    names = list(versions)
    first = left.selectbox("Baseline", [RECORDED, *names], key="baseline")
    second = right.selectbox("Candidate", names, index=len(names) - 1, key="candidate")
    left.caption(
        versions[first].description if first in versions else "Defective for failure cases"
    )
    right.caption(versions[second].description)
    baseline, candidate = versions.get(first), versions[second]
    needed = 2 * len(cases)
    approved = ui.approval(needed, "regression_approval")
    if st.button(
        f"Run {len(cases)} cases",
        type="primary",
        icon=":material/rule:",
        disabled=ui.busy("regression") or not approved,
        key="run_regression",
    ):
        workbench = context.workbench
        ui.launch(
            "regression",
            f"Regression suite, candidate {second}",
            (to_json(candidate), baseline),
            lambda job: workbench.run_regression(candidate, baseline, job.progress),
            simulations=needed,
            approved=approved,
        )
ui.show_job(ui.job_of("regression"))

reports = data.saved_results(workspace.regression_dir, "regression.json")
if not reports:
    st.info("Start the suite above.", title="No regression results yet", icon=":material/rule:")
    st.stop()


def label(index: int) -> str:
    """Describe a stored report."""
    report = reports[index].record
    baselines = sorted({c.baseline_system.name for c in report.comparisons})
    text = baselines[0] if len(baselines) == 1 else "recorded versions"
    return (
        f"{report.created_at_utc:%Y-%m-%d %H:%M} UTC: {text} → "
        f"{report.comparisons[0].candidate_system.name}"
    )


index = st.selectbox(
    "Suite", range(len(reports)), format_func=label, key=f"suite_{reports[0].record.report_id}"
)
saved = reports[index]
report = saved.record
outcomes = [c.outcome for c in report.comparisons]
with st.container(horizontal=True):
    for outcome, title in (
        (RegressionOutcome.FIXED_FAILURE, "Fixed failures"),
        (RegressionOutcome.PERSISTENT_FAILURE, "Persistent failures"),
        (RegressionOutcome.NEW_REGRESSION, "New regressions"),
        (RegressionOutcome.UNCHANGED_PASS, "Unchanged passes"),
        (RegressionOutcome.INVALID_COMPARISON, "Invalid comparisons"),
    ):
        st.metric(title, outcomes.count(outcome), border=True)
for line in summary_lines(report)[1:]:
    st.caption(line[0].upper() + line[1:])
for outcome, badge in OUTCOMES.items():
    for comparison in (c for c in report.comparisons if c.outcome is outcome):
        with st.expander(f"{badge} {ui.words(comparison.case_name)}"):
            for problem in comparison.problems:
                st.error(problem, icon=":material/error:")
            st.dataframe(
                ui.summary_table(
                    [
                        (f"baseline {comparison.baseline_system.name}", comparison.baseline),
                        (f"candidate {comparison.candidate_system.name}", comparison.candidate),
                    ]
                )
            )
st.caption(
    "A simulated failure of a defective baseline is expected: it shows that the case still "
    f"detects the defect. {SCOPE_NOTE}"
)
st.dataframe(
    pd.DataFrame(
        [
            {
                "Case": c.case_name,
                "Baseline": c.baseline.verdict.value.upper(),
                "Candidate": c.candidate.verdict.value.upper(),
                "Outcome": ui.words(c.outcome.value),
                "Satisfied": "yes" if c.accepted else "no",
            }
            for c in report.comparisons
        ]
    ),
    hide_index=True,
)
ui.downloads(report.report_id, to_json(report), saved.report_path, "regression")
