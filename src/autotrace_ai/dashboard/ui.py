"""Parts shared by the pages: the context, run selection, job control and labels."""

import re
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Final

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from autotrace_ai.dashboard import data
from autotrace_ai.dashboard.data import StoreInfo, Workspace
from autotrace_ai.dashboard.jobs import (
    APPROVAL_LIMIT,
    Job,
    JobRefusedError,
    JobRunner,
    JobStatus,
)
from autotrace_ai.dashboard.services import Workbench
from autotrace_ai.schemas.dataset import FindingStatus
from autotrace_ai.schemas.investigation import RunSummary

VERDICT_LABELS: Final = {
    "pass": ":green-badge[:material/check_circle: PASS]",
    "fail": ":red-badge[:material/cancel: FAIL]",
    "invalid": ":orange-badge[:material/help: INVALID]",
}
STATUS_LABELS: Final = {
    FindingStatus.HYPOTHESIS: ":gray-badge[:material/lightbulb: Hypothesis, not tested]",
    FindingStatus.SUPPORTED_CONTRIBUTING_FACTOR: (
        ":green-badge[:material/check_circle: Supported contributing factor]"
    ),
    FindingStatus.NOT_SUPPORTED: ":gray-badge[:material/block: Not supported]",
    FindingStatus.INCONCLUSIVE: ":orange-badge[:material/help: Inconclusive]",
}


@dataclass(frozen=True)
class Context:
    """What every page needs."""

    workspace: Workspace
    workbench: Workbench
    jobs: JobRunner
    store: StoreInfo | None


@st.cache_resource
def job_runner() -> JobRunner:
    """Return the one job runner of this process."""
    return JobRunner()


def context() -> Context:
    """Return the context that the application set for this rerun."""
    current: Context = st.session_state["context"]
    return current


TIME_FORMAT = "YYYY-MM-DD HH:mm"

_UNIT_SUFFIX = re.compile(r"_(m|s|mps|mps2|mps3)$")


def quantity(name: str) -> str:
    """Return the name of a measured quantity as words, without its unit suffix."""
    return words(_UNIT_SUFFIX.sub("", name))


def units(text: str) -> str:
    """Return a text of the reports with typographic exponents."""
    return text.replace("^2", "²").replace("^3", "³")


def words(value: str | None) -> str:
    """Return an identifier such as ``cut_in`` as words."""
    return "-" if value is None else value.replace("_", " ")


def header(title: str, purpose: str) -> None:
    """Show the title of a page and what it is for."""
    st.title(title)
    st.caption(purpose)


def chart(figure: go.Figure, key: str, alt: str) -> None:
    """Show a figure with an accessible description."""
    st.plotly_chart(
        figure, key=key, theme=None, alt=alt, config={"displaylogo": False, "scrollZoom": False}
    )


def require_store() -> StoreInfo:
    """Return the selected store and label sample data, or explain how to get one."""
    store = context().store
    if store is None:
        st.info(
            "Generate a dataset with `uv run autotrace-ai generate-dataset "
            "configs/datasets/initial_v1.json`, or run a scenario in the Simulation Lab.",
            title="No stored simulation runs",
            icon=":material/database:",
        )
        st.stop()
    if store.sample:
        st.info(
            "These are real simulation runs from the small dataset that comes with the project.",
            title="Sample data",
            icon=":material/science:",
        )
    return store


def failed_runs(store: StoreInfo) -> pd.DataFrame:
    """Return the failed runs of a store, or stop the page if there are none."""
    index = data.run_index(store.root)
    failed = index[index["verdict"] == "fail"] if not index.empty else index
    if failed.empty:
        st.info(
            "Choose another data source in the sidebar.",
            title=f"No failed runs in “{store.label}”",
            icon=":material/check_circle:",
        )
        st.stop()
    return failed


def select_run(runs: pd.DataFrame, key: str, label: str = "Failed run") -> str:
    """Let the user pick a run. The choice is kept when the page changes."""
    ids = runs["run_id"].tolist()
    described = {
        str(run_id): f"{run_id} · {words(str(family))} · {words(str(mode))}"
        for run_id, family, mode in zip(
            ids, runs["scenario_type"], runs["failure_mode"], strict=True
        )
    }
    remembered = st.session_state.get("selected_run")
    if st.session_state.get(key) not in ids:
        st.session_state[key] = remembered if remembered in ids else ids[0]
    chosen: str = st.selectbox(label, ids, format_func=lambda i: described[i], key=key)
    st.session_state["selected_run"] = chosen
    return chosen


def summary_table(runs: Sequence[tuple[str, RunSummary]]) -> pd.DataFrame:
    """Return the public outcome of several runs, one column per run."""

    def number(value: float | None, unit: str) -> str:
        return "-" if value is None else f"{value:.2f} {unit}"

    rows = {
        label: {
            "Verdict": run.verdict.value.upper(),
            "Most severe violation": words(run.failure_mode),
            "Violated requirements": ", ".join(run.violated_requirement_ids) or "none",
            "First violation": number(run.first_violation_time_s, "s"),
            "Collision": number(run.collision_time_s, "s"),
            "Smallest observed gap": number(run.min_observed_distance_m, "m"),
            "Smallest perceived TTC": number(run.min_perceived_ttc_s, "s"),
            "Peak deceleration": number(run.peak_deceleration_mps2, "m/s²"),
            "First emergency braking": number(run.first_aeb_time_s, "s"),
            "Final speed": number(run.final_speed_mps, "m/s"),
        }
        for label, run in runs
    }
    return pd.DataFrame(rows)


OBSERVED_NOTE: Final = (
    "Verdicts and violations come from the safety oracle. Gaps and TTC are what the vehicle "
    "observed; a sensing malfunction distorts them."
)


# Jobs.


def approval(simulations: int, key: str) -> bool:
    """Ask for approval if an experiment is large. Return whether it may start."""
    if simulations <= APPROVAL_LIMIT:
        return True
    return st.checkbox(
        f"I approve up to {simulations} simulations",
        key=key,
        help=f"More than {APPROVAL_LIMIT} simulations in one experiment need approval.",
    )


def launch(
    slot: str,
    title: str,
    parameters: Sequence[object],
    work: Callable[[Job], Any],
    *,
    simulations: int,
    approved: bool,
) -> Job | None:
    """Start a job for a page and remember it. A refusal is shown and returns ``None``."""
    current = context()
    identity = "\n".join(map(str, (current.workspace.data, *parameters)))
    try:
        job = current.jobs.submit(
            slot, title, identity, work, simulations=simulations, approved=approved
        )
    except JobRefusedError as exc:
        st.error(str(exc), title="Not started", icon=":material/block:")
        return None
    st.session_state[f"job_{slot}"] = job.job_id
    return job


def job_of(slot: str) -> Job | None:
    """Return the last job that this session started on a page."""
    return context().jobs.get(st.session_state.get(f"job_{slot}"))


def busy(slot: str) -> bool:
    """Whether the page's job is still active; its start button is then disabled."""
    job = job_of(slot)
    return job is not None and job.active


def show_job(job: Job | None) -> None:
    """Show the progress of a job, or why it failed. A finished job shows nothing."""
    if job is None:
        return
    if job.active:
        _live_job(job.job_id)
    elif job.status is JobStatus.FAILED:
        st.error(job.error, title=f"{job.title} failed", icon=":material/error:")


@st.fragment(run_every=0.7)
def _live_job(job_id: str) -> None:
    job = context().jobs.get(job_id)
    if job is None or not job.active:
        st.rerun()
    show_progress(job)


def show_progress(job: Job) -> None:
    """Show the state of an active job and ask for a pending approval."""
    with st.container(border=True):
        share = min(1.0, job.done / job.total) if job.total else 0.0
        st.progress(share, text=f"**{job.title}**: {job.status.value}")
        for line in job.log[-6:]:
            st.caption(line)
        if job.approval is not None:
            request = job.approval
            st.warning(
                f"`{request.call.tool.value}` may run up to {request.max_simulations} "
                f"simulations: {request.reason}. {request.remaining_simulations} are left in "
                "the budget.",
                title="Your approval is needed",
                icon=":material/front_hand:",
            )
            with st.container(horizontal=True):
                if st.button("Approve", type="primary", key=f"approve_{job.job_id}"):
                    job.answer(True)
                if st.button("Deny", key=f"deny_{job.job_id}"):
                    job.answer(False)


def downloads(name: str, json_text: str, report: Path | str | None, key: str) -> None:
    """Offer a record as JSON and its report as Markdown."""
    text = report
    if isinstance(report, Path):
        text = report.read_text(encoding="utf-8") if report.is_file() else None
    with st.container(horizontal=True):
        st.download_button(
            "Download JSON",
            json_text,
            f"{name}.json",
            "application/json",
            icon=":material/download:",
            key=f"{key}_json",
            on_click="ignore",
        )
        if text is not None:
            st.download_button(
                "Download Markdown report",
                str(text),
                f"{name}.md",
                "text/markdown",
                icon=":material/description:",
                key=f"{key}_md",
                on_click="ignore",
            )
