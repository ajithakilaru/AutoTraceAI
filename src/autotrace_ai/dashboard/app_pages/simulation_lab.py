"""Page: run a scenario, watch it and see how the safety oracle judged it."""

import pandas as pd
import streamlit as st

from autotrace_ai.dashboard import charts, data, scenarios, ui
from autotrace_ai.schemas.io import to_json

ui.header(
    "Simulation Lab",
    "Run a scenario in HighwayEnv with a version of the driving software. No fault is injected.",
)
context = ui.context()
files = data.scenario_files(context.workspace)
versions = {v.name: v for v in data.systems(context.workspace)}
if not files or not versions:
    st.error(
        "Start the dashboard in the project folder, or set `AUTOTRACE_ROOT` to it.",
        title="No scenarios or software versions found",
        icon=":material/folder_off:",
    )
    st.stop()

with st.container(border=True):
    left, right = st.columns(2)
    remembered = st.session_state.get("lab_scenario")
    names = list(files)
    chosen = left.selectbox(
        "Scenario", names, index=names.index(remembered) if remembered in names else 0
    )
    st.session_state["lab_scenario"] = chosen
    system = versions[right.selectbox("Software version", list(versions), key="lab_system")]
    right.caption(system.description)
    scenario, problems = scenarios.parse(files[chosen].read_text(encoding="utf-8"))
    if scenario is None or problems:
        st.error(
            "\n".join(f"- **{where}**: {what}" for where, what in problems),
            title="This scenario cannot be simulated",
            icon=":material/error:",
        )
        st.stop()
    left.caption(
        f"{scenario.description} {scenario.simulation.duration_s:g} s, "
        f"{len(scenario.actors)} traffic vehicle(s), seed {scenario.simulation.seed}."
    )
    if st.button(
        "Run simulation",
        type="primary",
        icon=":material/play_arrow:",
        disabled=ui.busy("simulate"),
        key="run_simulation",
    ):
        workbench, selected = context.workbench, scenario
        ui.launch(
            "simulate",
            f"Simulation of {scenario.name}",
            (to_json(scenario), to_json(system)),
            lambda job: workbench.simulate(selected, system, job.progress).run_id,
            simulations=1,
            approved=True,
        )
job = ui.job_of("simulate")
ui.show_job(job)
if job is not None and job.result is not None:
    st.session_state["lab_run"] = job.result
run_id = st.session_state.get("lab_run")
if run_id is None:
    st.info(
        "The result appears here: replay, telemetry and safety metrics.",
        title="Run a simulation to begin",
        icon=":material/play_circle:",
    )
    st.stop()

run = context.workbench.lab_run(run_id)
result = run.observed.result
assert result is not None  # only executed runs are stored
verdict = run.observed.verdict.value
st.subheader(f"Result: {run.scenario.name}")
st.markdown(f"{ui.VERDICT_LABELS[verdict]} with `{run.system.name}`, run `{run.run_id}`")
st.caption(
    f"{len(result.samples)} control steps, ended by {ui.words(result.termination_reason.value)}. "
    f"{result.metadata.backend_name} {result.metadata.backend_version}. The same scenario and "
    "version always give the same run, so a repeated request shows the stored one."
)
for reason in run.invalid_reasons:
    st.warning(reason, icon=":material/warning:")

road, telemetry, safety = st.tabs(["Replay", "Telemetry", "Safety metrics"])
with road:
    st.caption(
        "Recorded vehicle positions. The view follows the ego (blue). "
        "Lane width is stretched for "
        "readability."
    )
    ui.chart(charts.road_figure(run.replay), "lab_replay", "Animated top view of the run")
with telemetry:
    frame = data.telemetry_frame(result)
    ui.chart(
        charts.telemetry_figure([(run.system.name, frame)], run.observed.signature),
        "lab_telemetry",
        "Telemetry of the run over time",
    )
    with st.expander("Table"):
        st.dataframe(frame, hide_index=True)
with safety:
    st.caption(
        "Computed by the safety oracle from the true motion of the vehicles. Thresholds are "
        "project-specific research assumptions."
    )
    left, right = st.columns([2, 3])
    metrics = [(name, ui.units(value)) for name, value in run.metrics]
    left.dataframe(pd.DataFrame(metrics, columns=["Metric", "Value"]), hide_index=True)
    right.dataframe(
        pd.DataFrame(
            [
                {
                    "Requirement": r.requirement_id,
                    "Metric": r.metric,
                    "Limit": r.limit,
                    "Worst value": r.worst_value,
                    "Status": r.status,
                    "First violation": r.first_violation,
                }
                for r in run.requirements
            ]
        ),
        hide_index=True,
    )
    if verdict == "fail":
        st.info(
            "Choose “Laboratory runs” as the data source in the sidebar to look into this "
            "failure in the other labs.",
            icon=":material/lightbulb:",
        )
