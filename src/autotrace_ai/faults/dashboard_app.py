"""Entry point of the dashboard: ``uv run autotrace-ai dashboard``.

It joins the blind pages with the execution layer. It belongs to that layer, because the
workbench holds hidden setups; the pages only see the protocol.
"""

from pathlib import Path

import streamlit as st

import autotrace_ai.benchmarks
import autotrace_ai.dashboard
from autotrace_ai import __version__
from autotrace_ai.dashboard.data import Workspace
from autotrace_ai.dashboard.ui import Context, job_runner
from autotrace_ai.faults.dashboard import LocalWorkbench

PAGES = Path(autotrace_ai.dashboard.__path__[0]) / "app_pages"
EVALUATION = Path(autotrace_ai.benchmarks.__path__[0]) / "evaluation_page.py"

st.set_page_config(page_title="AutoTrace AI", page_icon=":material/route:", layout="wide")
navigation = st.navigation(
    {
        "Status": [
            st.Page(
                PAGES / "overview.py",
                title="Overview",
                icon=":material/dashboard:",
                default=True,
            )
        ],
        "Simulate": [
            st.Page(
                PAGES / "scenario_manager.py",
                title="Scenario Manager",
                icon=":material/edit_road:",
            ),
            st.Page(
                PAGES / "simulation_lab.py", title="Simulation Lab", icon=":material/play_circle:"
            ),
        ],
        "Diagnose": [
            st.Page(
                PAGES / "failure_explorer.py",
                title="Failure Explorer",
                icon=":material/search:",
            ),
            st.Page(PAGES / "clustering.py", title="ML Clustering", icon=":material/scatter_plot:"),
            st.Page(
                PAGES / "counterfactual_lab.py",
                title="Counterfactual Lab",
                icon=":material/science:",
            ),
            st.Page(
                PAGES / "ai_investigator.py",
                title="AI Investigator",
                icon=":material/troubleshoot:",
            ),
        ],
        "Verify": [
            st.Page(
                PAGES / "scenario_minimizer.py",
                title="Scenario Minimizer",
                icon=":material/compress:",
            ),
            st.Page(
                PAGES / "regression_testing.py",
                title="Regression Testing",
                icon=":material/rule:",
            ),
        ],
        "Evaluate": [
            st.Page(
                PAGES / "benchmarks_reports.py",
                title="Benchmarks and Reports",
                icon=":material/analytics:",
            ),
            st.Page(EVALUATION, title="Ground-truth Evaluation", icon=":material/visibility:"),
        ],
    }
)
workspace = Workspace.from_environment()
stores = {store.label: store for store in workspace.stores()}
with st.sidebar:
    store = None
    if stores:
        labels = list(stores)
        remembered = st.session_state.get("store_label")
        label = st.selectbox(
            "Data source", labels, index=labels.index(remembered) if remembered in labels else 0
        )
        st.session_state["store_label"] = label
        store = stores[label]
        st.caption(store.note)
    st.caption(
        f"AutoTrace AI {__version__}. Research software for simulation. Not a safety assessment "
        "of a real vehicle."
    )
st.session_state["context"] = Context(workspace, LocalWorkbench(workspace), job_runner(), store)
navigation.run()
