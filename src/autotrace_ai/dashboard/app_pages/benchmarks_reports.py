"""Page: published benchmark results and exports of stored reports."""

import json
import re

import streamlit as st

from autotrace_ai.dashboard import charts, data, markdown, ui
from autotrace_ai.schemas.io import to_json

ui.header(
    "Benchmarks and Reports",
    "Measured results of the research benchmarks, as committed in `benchmarks/`, and exports of "
    "stored experiments.",
)
workspace = ui.context().workspace
benchmarks, exports = st.tabs(["Benchmark results", "Experiment reports"])
with benchmarks:
    paths = {ui.words(p.stem).capitalize(): p for p in (workspace.root / "benchmarks").glob("*.md")}
    if not paths:
        st.info(
            "Start the dashboard in the project folder, or set `AUTOTRACE_ROOT` to it.",
            title="No benchmark reports found",
            icon=":material/folder_off:",
        )
    else:
        st.info(
            "The scores compare finished results with hidden fault labels. Only totals are shown "
            "here; single runs are compared under Ground-truth Evaluation.",
            icon=":material/analytics:",
        )
        name = st.selectbox("Benchmark", sorted(paths), key="benchmark")
        text = paths[name].read_text(encoding="utf-8")
        tables = markdown.tables(text)
        for number, table in enumerate(tables):
            for column, axis in (
                ("Mean tests", "simulations until the first supported finding (fewer is better)"),
                ("First correct", "failures with a correct first hypothesis (%)"),
            ):
                points = markdown.intervals(table, column)
                if points is not None:
                    st.markdown(f"**{table.section}: {column.lower()}, 95% interval**")
                    ui.chart(
                        charts.interval_figure(*points, axis),
                        f"benchmark_{number}",
                        f"{column} of {len(points[0])} methods with 95% intervals",
                    )
        with st.expander(
            "Full report", expanded=not any("Mean tests" in t.columns for t in tables)
        ):
            # One heading level lower than the page title, and without local image links.
            shown = re.sub(r"!\[[^\]]*\]\([^)]*\)", "", text)
            st.markdown(re.sub(r"(?m)^#", "##", shown))
        content = {
            "source": f"benchmarks/{paths[name].name}",
            "tables": [
                {"section": t.section, "columns": t.columns, "rows": t.rows} for t in tables
            ],
        }
        ui.downloads(paths[name].stem, json.dumps(content, indent=2) + "\n", text, "benchmark")
with exports:
    kinds = {
        "Counterfactual investigations": (workspace.investigations_dir, "investigation.json"),
        "Scenario minimizations": (workspace.minimizations_dir, "minimization.json"),
        "Regression suites": (workspace.regression_dir, "regression.json"),
        "AI Investigator records": (workspace.agent_dir, "agent_record.json"),
    }
    kind = st.selectbox("Kind", list(kinds), key="report_kind")
    results = data.saved_results(*kinds[kind])
    if not results:
        st.info(
            "Run one of the labs first.", title="No stored results", icon=":material/description:"
        )
    else:
        index = st.selectbox(
            "Report",
            range(len(results)),
            format_func=lambda i: (
                f"{results[i].record.created_at_utc:%Y-%m-%d %H:%M} UTC, {results[i].root.name}"
            ),
            key=f"report_{kind}",
        )
        saved = results[index]
        ui.downloads(saved.root.name, to_json(saved.record), saved.report_path, "report")
        if saved.report_path.is_file():
            with st.container(border=True):
                body = saved.report_path.read_text(encoding="utf-8")
                st.markdown(re.sub(r"(?m)^#", "##", body))
