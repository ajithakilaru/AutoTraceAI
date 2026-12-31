"""Page: search failed runs and look at one of them."""

import pandas as pd
import streamlit as st

from autotrace_ai.dashboard import charts, data, ui
from autotrace_ai.schemas.io import to_json

ui.header(
    "Failure Explorer",
    "Search failed runs and inspect what the vehicle recorded. Injected faults and true "
    "distances are not shown here.",
)
store = ui.require_store()
failed = ui.failed_runs(store)

with st.container(horizontal=True, vertical_alignment="bottom"):
    text = st.text_input("Run identifier contains", key="failure_search")
    families = st.multiselect(
        "Scenario family", sorted(failed["scenario_type"].unique()), format_func=ui.words
    )
    modes = st.multiselect(
        "Failure mode", sorted(failed["failure_mode"].unique()), format_func=ui.words
    )
    requirement_ids = sorted(
        {r for ids in failed["violated_requirement_ids"] for r in ids.split(", ")}
    )
    violated = st.multiselect("Violated requirement", requirement_ids)
shown = failed
if text:
    shown = shown[shown["run_id"].str.contains(text.strip(), regex=False)]
if families:
    shown = shown[shown["scenario_type"].isin(families)]
if modes:
    shown = shown[shown["failure_mode"].isin(modes)]
for requirement in violated:
    shown = shown[shown["violated_requirement_ids"].str.contains(requirement, regex=False)]
st.caption(f"{len(shown):,} of {len(failed):,} failed runs")
if shown.empty:
    st.info("Remove a filter to see more.", title="No run matches", icon=":material/filter_alt:")
    st.stop()
st.dataframe(
    shown[
        [
            "run_id",
            "scenario_type",
            "failure_mode",
            "violated_requirement_ids",
            "first_violation_time_s",
            "collision_time_s",
            "seed",
            "created_at_utc",
        ]
    ],
    hide_index=True,
    height="auto" if len(shown) < 7 else 260,
    column_config={
        "run_id": "Run",
        "scenario_type": "Scenario family",
        "failure_mode": "Most severe violation",
        "violated_requirement_ids": "Violated",
        "first_violation_time_s": st.column_config.NumberColumn(
            "First violation (s)", format="%.2f"
        ),
        "collision_time_s": st.column_config.NumberColumn("Collision (s)", format="%.2f"),
        "seed": st.column_config.NumberColumn("Seed", format="%d"),
        "created_at_utc": st.column_config.DatetimeColumn("Simulated (UTC)", format=ui.TIME_FORMAT),
    },
)

run_id = ui.select_run(shown, "explorer_run", "Run to inspect")
record = data.run_record(store.root, run_id)
signature, scenario = record.signature, record.scenario
assert signature is not None  # every failed run has one
with st.container(horizontal=True):
    st.metric("Most severe violation", ui.words(signature.failure_mode.value), border=True)
    st.metric("First violation", f"{signature.first_violation_time_s:.2f} s", border=True)
    st.metric("Measured speed then", f"{signature.ego_speed_at_violation_mps:.1f} m/s", border=True)
    st.metric("Vehicle involved", signature.affected_actor_id or "none", border=True)

telemetry, events, controller, setup = st.tabs(
    ["Telemetry", "Failure events", "Controller states", "Scenario"]
)
frame = None if record.result is None else data.telemetry_frame(record.result)
with telemetry:
    if frame is None:
        st.warning("No telemetry was stored for this run.", icon=":material/warning:")
    else:
        st.caption(ui.OBSERVED_NOTE)
        ui.chart(
            charts.telemetry_figure([(run_id, frame)], signature),
            "explorer_telemetry",
            "Telemetry of the failed run over time",
        )
        with st.expander("Table"):
            st.dataframe(frame, hide_index=True)
with events:
    st.dataframe(
        pd.DataFrame(
            [
                {
                    "Time (s)": e.time_s,
                    "Event": ui.words(e.kind.value),
                    "Detail": e.requirement_id or ui.words(e.detail or None),
                    "Vehicle": e.actor_id or "-",
                }
                for e in signature.event_pattern
            ]
        ),
        hide_index=True,
    )
with controller:
    if frame is None:
        st.warning("No controller states were stored for this run.", icon=":material/warning:")
    else:
        st.dataframe(charts.state_durations(frame), hide_index=True)
with setup:
    st.caption(f"Scenario hash `{scenario.scenario_hash()}`")
    st.json(scenario.model_dump(mode="json"), expanded=1)
ui.downloads(run_id, to_json(signature), None, "explorer_signature")
