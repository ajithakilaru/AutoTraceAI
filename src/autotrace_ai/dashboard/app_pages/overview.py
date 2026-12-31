"""Page: what has been simulated, what failed, and what was found."""

import pandas as pd
import streamlit as st

from autotrace_ai.counterfactual.report import conclusion_text
from autotrace_ai.dashboard import charts, data, ui
from autotrace_ai.regression.report import SCOPE_NOTE
from autotrace_ai.schemas.regression import RegressionOutcome

ui.header("Overview", "Stored simulation runs, failures, investigations and regression status.")
workspace = ui.context().workspace
store = ui.require_store()
runs = data.run_index(store.root)
if runs.empty:
    st.info("The selected store holds no runs yet.", icon=":material/database:")
    st.stop()

counts = runs["verdict"].value_counts()
with st.container(horizontal=True):
    st.metric("Total simulations", f"{len(runs):,}", border=True, height="stretch")
    for verdict in ("pass", "fail", "invalid"):
        number = int(counts.get(verdict, 0))
        share = f"{number / len(runs):.1%} of all runs"
        st.metric(
            verdict.capitalize(),
            f"{number:,}",
            share,
            delta_color="off",
            delta_arrow="off",
            border=True,
        )
st.caption(
    f"Data source: {store.label}, `{store.root.name}`. Verdicts come from the deterministic safety "
    "oracle; its thresholds are project-specific research assumptions."
)

left, right = st.columns(2)
with left, st.container(border=True, height="stretch"):
    st.subheader("Verdict by scenario family")
    table = pd.crosstab(runs["scenario_type"], runs["verdict"])
    ui.chart(charts.verdict_figure(table), "overview_verdicts", "Verdicts per scenario family")
    with st.expander("Table"):
        st.dataframe(table)
with right, st.container(border=True, height="stretch"):
    st.subheader("Failure distribution")
    st.caption("Most severe violation of each failed run")
    modes = runs["failure_mode"].dropna().value_counts()
    if modes.empty:
        st.info("No run failed.", icon=":material/check_circle:")
    else:
        ui.chart(
            charts.bar_figure([str(m) for m in modes.index], modes.tolist(), "failed runs"),
            "overview_failures",
            f"Most frequent failure: {ui.words(str(modes.index[0]))}",
        )

st.subheader("Recent investigations")
rows = [
    {
        "Started (UTC)": saved.record.created_at_utc,
        "Type": "Counterfactual",
        "Run": saved.record.original.run_id,
        "Outcome": conclusion_text(saved.record),
        "Simulations": saved.record.simulations_used,
    }
    for saved in data.saved_results(workspace.investigations_dir, "investigation.json")
]
rows += [
    {
        "Started (UTC)": saved.record.created_at_utc,
        "Type": "Minimization",
        "Run": saved.record.original.run_id,
        "Outcome": f"{ui.words(saved.record.status.value)}, complexity "
        f"{saved.record.original_complexity.total} → {saved.record.minimized_complexity.total}",
        "Simulations": saved.record.simulations_used,
    }
    for saved in data.saved_results(workspace.minimizations_dir, "minimization.json")
]
rows += [
    {
        "Started (UTC)": saved.record.created_at_utc,
        "Type": "AI Investigator",
        "Run": saved.record.selected_run_id or "-",
        "Outcome": f"{ui.words(saved.record.status.value)}: {saved.record.request}",
        "Simulations": saved.record.simulations_used,
    }
    for saved in data.saved_results(workspace.agent_dir, "agent_record.json")
]
if rows:
    recent = pd.DataFrame(rows).sort_values("Started (UTC)", ascending=False).head(10)
    st.dataframe(
        recent,
        hide_index=True,
        column_config={"Started (UTC)": st.column_config.DatetimeColumn(format=ui.TIME_FORMAT)},
    )
    st.caption("From all data sources, newest first.")
else:
    st.info(
        "Start one in the Counterfactual Lab or ask the AI Investigator.",
        title="No investigations yet",
        icon=":material/science:",
    )

st.subheader("Regression status")
reports = data.saved_results(workspace.regression_dir, "regression.json")
if not reports:
    st.info(
        "Compare two software versions on the Regression Testing page.",
        title="No regression results yet",
        icon=":material/rule:",
    )
else:
    report = reports[0].record
    satisfied = sum(c.accepted for c in report.comparisons)
    outcomes = [c.outcome for c in report.comparisons]
    with st.container(horizontal=True):
        st.metric("Cases satisfied", f"{satisfied} of {len(outcomes)}", border=True)
        for outcome, label in (
            (RegressionOutcome.FIXED_FAILURE, "Fixed failures"),
            (RegressionOutcome.PERSISTENT_FAILURE, "Persistent failures"),
            (RegressionOutcome.NEW_REGRESSION, "New regressions"),
        ):
            st.metric(label, outcomes.count(outcome), border=True)
    st.caption(
        f"Latest suite, {report.created_at_utc:%Y-%m-%d %H:%M} UTC, candidate "
        f"`{report.comparisons[0].candidate_system.name}`. {SCOPE_NOTE}"
    )
