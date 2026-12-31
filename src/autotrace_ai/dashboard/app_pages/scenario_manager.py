"""Page: create, edit, validate, import and export scenarios."""

from typing import Any

import streamlit as st

from autotrace_ai.dashboard import charts, data, scenarios, ui
from autotrace_ai.schemas.io import load_scenario, save_json, to_json
from autotrace_ai.schemas.safety import SafetyMetric
from autotrace_ai.schemas.scenario import ScenarioType

ui.header(
    "Scenario Manager",
    "Create and edit driving scenarios. Every change is checked against the scenario schema and "
    "the feasibility rules.",
)
workspace = ui.context().workspace
state = st.session_state


def start_from(values: dict[str, Any]) -> None:
    """Load values into fresh widgets."""
    state["draft_base"] = values
    state["draft"] = values
    state["draft_version"] = state.get("draft_version", 0) + 1


def load_template() -> None:
    """Load the chosen file."""
    path = data.scenario_files(workspace)[state["template"]]
    start_from(load_scenario(path).model_dump(mode="json"))


# Where to start.

files = data.scenario_files(workspace)
with st.container(border=True):
    st.subheader("Start from")
    pick, load = st.tabs(["Scenario family", "Import JSON"])
    with pick:
        family = st.segmented_control(
            "Scenario family",
            list(ScenarioType),
            default=ScenarioType.CUT_IN,
            format_func=lambda t: ui.words(t.value).capitalize(),
            required=True,
        )
        options = [n for n, p in files.items() if load_scenario(p).scenario_type is family]
        with st.container(horizontal=True, vertical_alignment="bottom"):
            st.selectbox("Template", options, key="template", placeholder="No template")
            st.button(
                "Load template",
                on_click=load_template,
                disabled=not options,
                icon=":material/file_open:",
                key="load_template",
            )
    with load:
        upload = st.file_uploader("Scenario JSON", type="json", key="scenario_upload")
        if upload is not None:
            text = upload.getvalue().decode("utf-8", errors="replace")
            imported, problems = scenarios.parse(text)
            if imported is None:
                st.error(
                    "\n".join(f"- **{where}**: {what}" for where, what in problems),
                    title="The file is not a valid scenario",
                    icon=":material/error:",
                )
            else:
                st.success(f"`{imported.name}` is valid.", icon=":material/check_circle:")
                st.button(
                    "Edit imported scenario",
                    on_click=start_from,
                    args=(imported.model_dump(mode="json"),),
                    key="use_import",
                )

if "draft" not in state:
    if not options:
        st.info("Import a scenario to begin.", icon=":material/upload:")
        st.stop()
    start_from(load_scenario(files[options[0]]).model_dump(mode="json"))
version = state["draft_version"]
if f"name_{version}" not in state:  # the page was left and its widgets are gone
    start_from(state["draft"])
    version = state["draft_version"]
base = state["draft_base"]

# Editing.

general, vehicles, events, controller, requirements = st.tabs(
    ["Road and timing", "Vehicles", "Events", "Controller", "Safety requirements"]
)
with general:
    left, right = st.columns(2)
    name = left.text_input(
        "Name", base["name"], key=f"name_{version}", help="Lower case letters, digits and _."
    )
    kind = right.selectbox(
        "Scenario family",
        list(ScenarioType),
        index=[t.value for t in ScenarioType].index(base["scenario_type"]),
        format_func=lambda t: ui.words(t.value).capitalize(),
        key=f"type_{version}",
        help="Selects extra checks. A cut-in, for example, needs a vehicle that changes into "
        "the ego lane.",
    )
    description = st.text_input("Description", base["description"], key=f"description_{version}")
    cells = st.columns(3)
    lane_count = cells[0].number_input(
        "Lanes", value=base["lane_count"], step=1, key=f"lanes_{version}"
    )
    lane_width = cells[1].number_input(
        "Lane width (m)", value=float(base["lane_width_m"]), step=0.1, key=f"width_{version}"
    )
    seed = cells[2].number_input(
        "Seed", value=base["simulation"]["seed"], step=1, key=f"seed_{version}"
    )
    duration = cells[0].number_input(
        "Duration (s)",
        value=float(base["simulation"]["duration_s"]),
        step=1.0,
        key=f"duration_{version}",
    )
    time_step = cells[1].number_input(
        "Physics step (s)",
        value=float(base["simulation"]["time_step_s"]),
        step=0.01,
        format="%.3f",
        key=f"step_{version}",
    )
    control_period = cells[2].number_input(
        "Control period (s)",
        value=float(base["simulation"]["control_period_s"]),
        step=0.05,
        format="%.3f",
        key=f"period_{version}",
    )
with vehicles:
    st.caption(
        "`ego` is the vehicle under test. Lane 0 is the rightmost lane. Positions are vehicle "
        "centres along the road. Background vehicles are optional traffic."
    )
    vehicle_edit = st.data_editor(
        scenarios.vehicle_table(base),
        num_rows="dynamic",
        hide_index=True,
        key=f"vehicles_{version}",
        alt="Vehicles of the scenario",
    )
with events:
    st.caption(
        "`speed_change` needs a target speed and a rate. `lane_change` needs a target lane and "
        "a duration. Leave the other cells empty."
    )
    event_edit = st.data_editor(
        scenarios.event_table(base),
        num_rows="dynamic",
        hide_index=True,
        key=f"events_{version}",
        column_config={
            "event_type": st.column_config.SelectboxColumn(options=["speed_change", "lane_change"])
        },
        alt="Scripted events of the scenario",
    )
with controller:
    set_speed = st.number_input(
        "Set speed (m/s)",
        value=float(base["controller"]["desired_speed_mps"]),
        step=1.0,
        key=f"set_speed_{version}",
    )
    st.caption(
        f"Tuning `{base['controller']['parameters']['name']}`. The controller is simulation-only "
        "and not production driving software."
    )
    parameter_edit = st.data_editor(
        scenarios.parameter_table(base),
        disabled=["parameter", "unit", "meaning"],
        hide_index=True,
        key=f"parameters_{version}",
        alt="Controller tuning",
    )
with requirements:
    st.caption("Thresholds are project-specific research assumptions, not an automotive standard.")
    requirement_edit = st.data_editor(
        scenarios.requirement_table(base),
        num_rows="dynamic",
        hide_index=True,
        key=f"requirements_{version}",
        column_config={
            "metric": st.column_config.SelectboxColumn(options=[m.value for m in SafetyMetric])
        },
        alt="Safety requirements",
    )

draft = scenarios.assemble(
    {
        "name": name,
        "description": description,
        "scenario_type": str(kind),
        "lane_count": lane_count,
        "lane_width_m": lane_width,
        "simulation": {
            "duration_s": duration,
            "time_step_s": time_step,
            "control_period_s": control_period,
            "seed": seed,
        },
    },
    vehicle_edit,
    event_edit,
    requirement_edit,
    {**base["controller"], "desired_speed_mps": set_speed},
    parameter_edit,
)
scenario, problems = scenarios.validate(draft)

# The result.

st.subheader("Validation")
if problems:
    st.error(
        "\n".join(f"- **{where}**: {what}" for where, what in problems),
        title=f"{len(problems)} problem(s)",
        icon=":material/error:",
    )
if scenario is None:
    st.caption("The last valid version is kept until the problems are fixed.")
    st.stop()
state["draft"] = scenario.model_dump(mode="json")
if problems:
    st.stop()
st.success(
    f"Scenario hash `{scenario.scenario_hash()[:16]}…`",
    title="The scenario is valid and feasible",
    icon=":material/check_circle:",
)
ui.chart(charts.start_figure(scenario), "scenario_start", "Initial positions of all vehicles")

with st.container(horizontal=True, vertical_alignment="bottom"):
    st.download_button(
        "Export JSON",
        to_json(scenario),
        f"{scenario.name}.json",
        "application/json",
        icon=":material/download:",
        key="export_scenario",
        on_click="ignore",
    )
    target = workspace.scenarios_dir / f"{scenario.name}.json"
    replace = st.checkbox("Replace the saved file", key="replace") if target.exists() else True
    if st.button(
        "Save", type="primary", icon=":material/save:", disabled=not replace, key="save_scenario"
    ):
        target.parent.mkdir(parents=True, exist_ok=True)
        save_json(scenario, target)
        state["lab_scenario"] = f"{scenario.name} (saved)"
        st.toast(f"Saved {target.name}. It is selected in the Simulation Lab.")
