"""Page: shrink a failing scenario while its failure is preserved."""

import pandas as pd
import streamlit as st

from autotrace_ai.dashboard import charts, data, scenarios, ui
from autotrace_ai.minimization.report import (
    STATUS_TEXT,
    experiment_text,
    failure_preserved,
    reduction_percent,
    size_rows,
)
from autotrace_ai.schemas.agent import AgentConfig
from autotrace_ai.schemas.io import to_json
from autotrace_ai.schemas.minimization import AttemptOutcome, MinimizationConfig

ui.header(
    "Scenario Minimizer",
    "Remove vehicles, events and settings that the failure does not need. A simplification is "
    "accepted only if the same failure happens again.",
)
context = ui.context()
store = ui.require_store()
run_id = ui.select_run(ui.failed_runs(store), "minimizer_run")
record = data.run_record(store.root, run_id)

with st.container(border=True):
    budget = st.slider(
        "Simulation budget", 2, 100, AgentConfig().minimization_simulations, key="minimizer_budget"
    )
    config = MinimizationConfig(max_simulations=budget)
    approved = ui.approval(budget, "minimizer_approval")
    if st.button(
        "Minimize scenario",
        type="primary",
        icon=":material/compress:",
        disabled=ui.busy("minimize") or not approved,
        key="run_minimization",
    ):
        workbench, root = context.workbench, store.root
        ui.launch(
            "minimize",
            f"Minimization of {run_id}",
            (root, run_id, to_json(config)),
            lambda job: workbench.minimize(root, run_id, config, job.progress),
            simulations=budget,
            approved=approved,
        )
ui.show_job(ui.job_of("minimize"))

results = [
    s
    for s in data.saved_results(context.workspace.minimizations_dir, "minimization.json")
    if s.record.original.run_id == run_id
    and s.record.original.scenario_hash == record.scenario.scenario_hash()
]
if not results:
    st.info(
        "Start the minimization above.",
        title="This scenario has not been minimized yet",
        icon=":material/compress:",
    )
    st.stop()
finished = ui.job_of("minimize")
latest = None if finished is None else finished.result
start = next((i for i, s in enumerate(results) if s.record == latest), 0)
index = st.selectbox(
    "Minimization",
    range(len(results)),
    index=start,
    format_func=lambda i: (
        f"{results[i].record.created_at_utc:%Y-%m-%d %H:%M} UTC, budget "
        f"{results[i].record.config.max_simulations}"
    ),
    key=f"minimization_{run_id}_{len(results)}_{start}",
)
saved = results[index]
result = saved.record
before, after = result.original_complexity, result.minimized_complexity
accepted = [a for a in result.attempts if a.outcome is AttemptOutcome.ACCEPTED]
with st.container(horizontal=True):
    st.metric("Complexity", f"{before.total} → {after.total}", border=True)
    st.metric("Reduction", f"{reduction_percent(result):.0f} %", border=True)
    st.metric("Accepted reductions", f"{len(accepted)} of {len(result.attempts)}", border=True)
    st.metric(
        "Failure preserved", "yes" if failure_preserved(result) else "not tested", border=True
    )
st.markdown(STATUS_TEXT[result.status])
st.caption(experiment_text(result) + ".")

size, compare, attempts, preserved = st.tabs(
    ["Size", "Original and minimized", "Attempts", "Preserved failure"]
)
with size:
    ui.chart(
        charts.before_after_figure(
            [
                ("Optional vehicles", before.optional_actors, after.optional_actors),
                ("Events", before.events, after.events),
                (
                    "Configuration elements",
                    before.configuration_elements,
                    after.configuration_elements,
                ),
            ]
        ),
        "minimizer_size",
        f"Complexity fell from {before.total} to {after.total}",
    )
    st.dataframe(
        pd.DataFrame(size_rows(result), columns=["Size", "Original", "Minimized"]), hide_index=True
    )
with compare:
    for title, scenario in (
        ("Original", result.original_scenario),
        ("Minimized", result.minimized_scenario),
    ):
        st.subheader(title)
        content = scenario.model_dump(mode="json")
        ui.chart(
            charts.start_figure(scenario),
            f"minimizer_{title}",
            f"Initial positions, {title.lower()} scenario",
        )
        st.dataframe(scenarios.vehicle_table(content), hide_index=True)
        st.dataframe(scenarios.event_table(content), hide_index=True)
with attempts:
    outcome = st.segmented_control(
        "Show", ["All", "Accepted", "Rejected"], default="All", required=True, key="attempt_filter"
    )
    st.dataframe(
        pd.DataFrame(
            [
                {
                    "Attempt": a.attempt_id.rsplit("-", 1)[-1],
                    "Phase": ui.words(a.phase.value),
                    "Removed": ", ".join((*a.elements, *a.dependent_elements)),
                    "Outcome": ui.words(a.outcome.value),
                    "Why not": "; ".join(a.reasons) or "-",
                    "Run": a.run_id or "never executed",
                }
                for a in result.attempts
                if outcome == "All"
                or (outcome == "Accepted") == (a.outcome is AttemptOutcome.ACCEPTED)
            ],
            columns=["Attempt", "Phase", "Removed", "Outcome", "Why not", "Run"],
        ),
        hide_index=True,
    )
with preserved:
    criterion = result.criterion
    trigger = criterion.trigger
    st.markdown(
        f"- Failure mode: **{ui.words(criterion.failure_mode.value)}**\n"
        f"- Violated requirements, exactly: {', '.join(criterion.violated_requirement_ids)}\n"
        f"- Vehicle involved: {criterion.affected_actor_id or 'none'}\n"
        "- Triggering event: "
        + (
            "none"
            if trigger is None
            else f"{ui.words(trigger.event_type)} of `{trigger.actor_id}` at {trigger.time_s:.2f} s"
        )
        + f"\n- Delay to the violation: {criterion.delay_s:.2f} s, within "
        f"{criterion.timing_tolerance_s:g} s"
    )
    st.dataframe(
        ui.summary_table([("original", result.original), ("minimized", result.minimized_run)])
    )
    st.caption(ui.OBSERVED_NOTE)
st.download_button(
    "Download minimized scenario",
    to_json(result.minimized_scenario),
    f"{result.minimization_id}_scenario.json",
    "application/json",
    type="primary",
    icon=":material/download:",
    key="minimized_scenario",
    on_click="ignore",
)
ui.downloads(result.minimization_id, to_json(result), saved.report_path, "minimizer")
