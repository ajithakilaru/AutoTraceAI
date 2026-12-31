"""Page: test hypotheses about a failed run by repairing components."""

import pandas as pd
import streamlit as st

from autotrace_ai.counterfactual.hypotheses import generate_hypotheses
from autotrace_ai.counterfactual.report import conclusion_text, experiment_label
from autotrace_ai.dashboard import charts, data, ui
from autotrace_ai.schemas.agent import subject_of
from autotrace_ai.schemas.investigation import EvidenceEffect, InvestigationConfig
from autotrace_ai.schemas.io import to_json

EFFECTS = {
    EvidenceEffect.FAILURE_REMOVED: "failure removed",
    EvidenceEffect.FAILURE_REDUCED: "failure reduced",
    EvidenceEffect.FAILURE_CHANGED: "failure changed",
    EvidenceEffect.FAILURE_REMAINS: "failure remains",
    EvidenceEffect.NO_CHANGE: "no change at all",
    EvidenceEffect.UNUSABLE: "unusable run",
}

ui.header(
    "Counterfactual Lab",
    "Repeat a failed run with one component restored to nominal and see whether the failure "
    "disappears. The scenario and the seed stay the same.",
)
context = ui.context()
store = ui.require_store()
run_id = ui.select_run(ui.failed_runs(store), "counterfactual_run")
record = data.run_record(store.root, run_id)
if record.result is None:
    st.error("This run has no telemetry and cannot be investigated.", icon=":material/error:")
    st.stop()
if store.lab:
    st.info(
        "Repairs cover sensing and actuation. A defect in the software version itself is not "
        "among them; use Regression Testing for that.",
        icon=":material/info:",
    )
hypotheses = generate_hypotheses(record.result, record.scenario.simulation.control_period_s)

with st.container(border=True):
    st.subheader("Candidate interventions")
    st.caption("Ranked by telemetry indicators. Suspicion only orders the tests; it is no result.")
    st.dataframe(
        pd.DataFrame(
            [
                {
                    "Id": h.hypothesis_id,
                    "Restore to nominal": subject_of(h)
                    if h.components
                    else "every component (tests scenario difficulty)",
                    "Suspicion": h.suspicion,
                    "Indicators": "; ".join(
                        f"{ui.quantity(i.name)} "
                        + ("-" if i.value is None else ui.units(f"{i.value:.2f} {i.unit}"))
                        + (" (suspicious)" if i.suspicious else "")
                        for i in h.indicators
                    ),
                }
                for h in hypotheses
            ]
        ),
        hide_index=True,
        column_config={
            "Suspicion": st.column_config.ProgressColumn(
                min_value=0.0, max_value=1.0, format="%.2f"
            )
        },
    )
    mode = st.segmented_control(
        "Tests",
        ["Automatic, in ranked order", "Choose interventions"],
        default="Automatic, in ranked order",
        required=True,
        key="counterfactual_mode",
    )
    names = {h.hypothesis_id: subject_of(h) for h in hypotheses}
    chosen: list[str] | None = None
    if mode == "Choose interventions":
        chosen = st.multiselect(
            "Interventions",
            list(names),
            default=list(names)[:1],
            format_func=lambda i: f"{i}: {names[i]}",
            key=f"interventions_{run_id}",
        )
    stop_early = mode != "Choose interventions" and st.checkbox(
        "Stop once a repair removes the failure", help="Other factors then stay untested."
    )
    needed = 1 + (len(names) if chosen is None else len(chosen))
    config = InvestigationConfig(stop_at_first_support=stop_early)
    st.caption(f"Up to {needed} simulations, the reproduction of the original run included.")
    approved = ui.approval(needed, "counterfactual_approval")
    if st.button(
        "Run counterfactuals",
        type="primary",
        icon=":material/science:",
        disabled=ui.busy("counterfactual") or chosen == [] or not approved,
        key="run_counterfactuals",
    ):
        workbench, root = context.workbench, store.root
        ui.launch(
            "counterfactual",
            f"Investigation of {run_id}",
            (root, run_id, to_json(config), chosen),
            lambda job: workbench.investigate(root, run_id, config, chosen, job.progress),
            simulations=needed,
            approved=approved,
        )
ui.show_job(ui.job_of("counterfactual"))

original = data.saved_results(context.workspace.investigations_dir, "investigation.json")
results = [
    s
    for s in original
    if s.record.original.run_id == run_id
    and s.record.original.scenario_hash == record.scenario.scenario_hash()
]
if not results:
    st.info(
        "Run the counterfactuals to collect evidence.",
        title="This run has not been investigated yet",
        icon=":material/science:",
    )
    st.stop()

st.subheader("Evidence")
finished = ui.job_of("counterfactual")
latest = None if finished is None else finished.result
start = next((i for i, s in enumerate(results) if s.record == latest), 0)
index = st.selectbox(
    "Investigation",
    range(len(results)),
    index=start,
    format_func=lambda i: (
        f"{results[i].record.created_at_utc:%Y-%m-%d %H:%M} UTC, "
        f"{sum(f.tested for f in results[i].record.findings)} hypotheses tested"
    ),
    key=f"investigation_{run_id}_{len(results)}_{start}",
)
saved = results[index]
result = saved.record
if not result.reproduced:
    st.error(
        "Nothing was tested, because the original run did not repeat bit for bit.",
        title="Not reproduced",
        icon=":material/error:",
    )
st.markdown(f"**{conclusion_text(result)}**")
st.caption(
    f"{result.simulations_used} simulations. Supported means contributing in this scenario, not "
    "a sole root cause."
)
for hypothesis, finding in zip(result.hypotheses, result.findings, strict=True):
    with st.container(border=True):
        st.markdown(
            f"{ui.STATUS_LABELS[finding.status]} **{hypothesis.hypothesis_id}: "
            f"{ui.words(subject_of(hypothesis))}**"
        )
        st.markdown(finding.explanation)
        if finding.run_ids:
            st.caption("Runs: " + ", ".join(f"`{r}`" for r in finding.run_ids))
for note in result.ambiguities:
    st.caption(f"Open: {note}")

if result.evidence:
    labels = {
        e.counterfactual.run_id: experiment_label(x)
        for e in result.evidence
        for x in result.experiments
        if x.experiment_id == e.experiment_id
    }
    st.subheader("Comparison with the original run")
    st.caption(ui.OBSERVED_NOTE)
    st.dataframe(
        ui.summary_table(
            [("original", result.original)]
            + [(labels[e.counterfactual.run_id], e.counterfactual) for e in result.evidence]
        )
    )
    st.dataframe(
        pd.DataFrame(
            [
                {
                    "Counterfactual": labels[e.counterfactual.run_id],
                    "Tests": e.hypothesis_id,
                    "Effect": EFFECTS[e.effect],
                    "Resolved": ", ".join(e.resolved_requirement_ids) or "-",
                    "Introduced": ", ".join(e.introduced_requirement_ids) or "-",
                    "Telemetry differs from (s)": e.first_telemetry_difference_time_s,
                }
                for e in result.evidence
            ]
        ),
        hide_index=True,
    )
    compared = st.selectbox(
        "Counterfactual to plot",
        list(labels),
        format_func=lambda r: labels[r],
        key=f"plot_{result.investigation_id}_{index}",
    )
    other = data.run_record(saved.root, compared)
    curves = [("original", data.telemetry_frame(record.result))]
    if other.result is None:
        st.warning("This counterfactual run has no telemetry.", icon=":material/warning:")
    else:
        curves.append((labels[compared], data.telemetry_frame(other.result)))
    ui.chart(
        charts.telemetry_figure(curves, record.signature),
        "counterfactual_telemetry",
        "Telemetry of the original and the counterfactual run",
    )
ui.downloads(result.investigation_id, to_json(result), saved.report_path, "counterfactual")
