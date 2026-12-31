"""Page: ask the investigation agent in words."""

import streamlit as st

from autotrace_ai.agents.report import render_report
from autotrace_ai.dashboard import data, ui
from autotrace_ai.dashboard.jobs import HARD_LIMIT
from autotrace_ai.schemas.agent import AgentConfig, AgentRecord, ClaimKind, PolicyKind, ToolStatus
from autotrace_ai.schemas.io import to_json

GROUPS = {
    ClaimKind.SUPPORTED_CONTRIBUTING_FACTOR: (
        ":green-badge[:material/check_circle: Supported contributing factors]"
    ),
    ClaimKind.INCONCLUSIVE: ":orange-badge[:material/help: Inconclusive evidence]",
    ClaimKind.CANDIDATE_HYPOTHESIS: ":gray-badge[:material/lightbulb: Candidate hypotheses]",
    ClaimKind.NOT_SUPPORTED: ":gray-badge[:material/block: Not supported]",
    ClaimKind.OBSERVATION: ":blue-badge[:material/visibility: Observations]",
}
ICONS = {
    ToolStatus.OK: ":material/check:",
    ToolStatus.UNAVAILABLE: ":material/do_not_disturb_on:",
    ToolStatus.ERROR: ":material/error:",
    ToolStatus.REFUSED: ":material/block:",
}
RULES, MODEL = "Fixed rules", "Language model"


def show_record(record: AgentRecord, key: str) -> None:
    """Show an answer: conclusions with evidence, then what was done."""
    st.caption(
        f"Status: **{ui.words(record.status.value)}**. {record.simulations_used} of at most "
        f"{record.config.max_simulations} simulations. Choices by "
        + ("fixed rules." if record.policy is PolicyKind.DETERMINISTIC else "a language model.")
    )
    for notice in record.notices:
        st.warning(notice, icon=":material/info:")
    values = {(e.run_id, e.metric): e for e in record.evidence}
    for kind, title in GROUPS.items():
        findings = [f for f in record.findings if f.kind is kind]
        if not findings:
            continue
        st.markdown(title)
        for finding in findings:
            cited = []
            for ref in finding.evidence:
                item = values[ref.run_id, ref.metric]
                cited.append(
                    f"`{ref.run_id}` {ref.metric} = {item.value} {item.unit or ''}".strip()
                )
            st.markdown(f"- {finding.statement}", help="Evidence: " + "; ".join(cited))
    if not record.findings:
        st.markdown("No finding is supported by the available evidence.")
    with st.expander(f"Tool calls ({len(record.tool_results)})", icon=":material/construction:"):
        for result in record.tool_results:
            arguments = ", ".join(f"{k}={v}" for k, v in result.call.arguments.items())
            st.markdown(
                f"{ICONS[result.status]} `{result.call.tool.value}({arguments})`: "
                f"{result.status.value}"
                + (f", {result.simulations_used} simulations" if result.simulations_used else "")
            )
            if result.message:
                st.caption(result.message)
    with st.expander(f"Evidence ({len(record.evidence)} values)", icon=":material/fact_check:"):
        st.dataframe(
            [
                {
                    "Run": e.run_id,
                    "Metric": e.metric,
                    "Value": str(e.value),
                    "Unit": e.unit or "",
                    "Tool": e.source.value,
                }
                for e in record.evidence
            ],
            hide_index=True,
        )
    ui.downloads(record.record_id, to_json(record), render_report(record), key)


ui.header(
    "AI Investigator",
    "Ask about recorded runs. Findings cite runs and metrics; the simulation engines decide "
    "what is supported. The agent does not know injected faults and never declares a system safe.",
)
context = ui.context()
store = ui.require_store()
problem = context.workbench.language_model_problem()
with st.container(border=True):
    left, right = st.columns([3, 2])
    mode = left.segmented_control(
        "Choices made by", [RULES, MODEL], default=RULES, required=True, key="agent_mode"
    )
    budget = right.slider(
        "Simulation budget",
        0,
        HARD_LIMIT,
        AgentConfig().max_simulations,
        key="agent_budget",
        help="Large experiments also ask for approval while the investigation runs.",
    )
    ready = True
    if mode == RULES:
        left.caption(
            "Works without a language model. Name a run and say plainly what to do, for example "
            "“Investigate run …”."
        )
    elif problem is not None:
        ready = False
        st.warning(problem, title="No language model configured", icon=":material/key_off:")
    else:
        ready = left.checkbox(
            "Send my request and public run metrics to the configured provider; this costs money",
            key="agent_consent",
        )

chat = st.session_state.setdefault("chat", [])
runs = data.run_index(store.root)
failed = runs[runs["verdict"] == "fail"] if not runs.empty else runs
request = None
if not chat and not failed.empty:
    example = st.session_state.get("selected_run")
    if example not in set(failed["run_id"]):
        example = failed["run_id"].iloc[0]
    st.markdown("Try one of these:")
    for number, text in enumerate(
        ("List the failed runs", f"Investigate run {example}", "Show the regression results")
    ):
        if st.button(text, key=f"suggestion_{number}", disabled=not ready):
            request = text
request = (
    st.chat_input(
        "Ask about a recorded run",
        disabled=not ready or ui.busy("agent"),
        max_chars=2000,
        key="agent_request",
    )
    or request
)
if request and request.strip():
    policy = PolicyKind.DETERMINISTIC if mode == RULES else PolicyKind.LLM
    workbench, root, question = context.workbench, store.root, request.strip()
    # The agent asks for approval itself before each large experiment.
    job = ui.launch(
        "agent",
        "Investigation",
        (root, question, policy.value, budget),
        lambda job: workbench.ask(root, question, policy, budget, job.progress, job.ask),
        simulations=budget,
        approved=True,
    )
    if job is not None and job.job_id not in [entry["job"] for entry in chat]:
        chat.append({"request": question, "job": job.job_id})
        st.rerun()
for position, entry in enumerate(chat):
    with st.chat_message("user", avatar=":material/person:"):
        st.markdown(entry["request"])
    with st.chat_message("assistant", avatar=":material/troubleshoot:"):
        job = context.jobs.get(entry["job"])
        if job is None:
            st.caption("This answer is no longer in memory. See the stored records below.")
            continue
        ui.show_job(job)
        if job.result is not None:
            show_record(job.result, f"chat_{position}")

records = data.saved_results(context.workspace.agent_dir, "agent_record.json")
if records:
    with st.expander(f"Stored investigations ({len(records)})", icon=":material/history:"):
        index = st.selectbox(
            "Record",
            range(len(records)),
            format_func=lambda i: (
                f"{records[i].record.created_at_utc:%Y-%m-%d %H:%M} UTC: "
                f"{records[i].record.request}"
            ),
            key="agent_history",
        )
        with st.container(border=True):
            show_record(records[index].record, "history")
