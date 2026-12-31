"""Page: groups of similar failures."""

import pandas as pd
import streamlit as st

from autotrace_ai.dashboard import charts, data, ui

ui.header(
    "ML Clustering",
    "Groups of failed runs with similar public features. A cluster does not name a mechanism.",
)
store = ui.require_store()
entries, outdated = data.clusterings(store.root)


def update_commands(names: list[str]) -> list[str]:
    """Return the commands that create outdated clusterings again, clusterings first."""
    folders = sorted({tuple(name.split("/")[:2]) for name in names}, reverse=True)
    return [
        f"uv run autotrace-ai cluster --dataset {dataset}"
        if kind == "clustering"
        else f"uv run --extra cpu autotrace-ai autoencoder --dataset {dataset}"
        for kind, dataset in folders
    ]


if outdated:
    st.warning(
        "Stored in an older format: " + ", ".join(f"`{name}`" for name in outdated) + ". "
        "To update them, run "
        + ", then ".join(f"`{command}`" for command in update_commands(outdated))
        + ".",
        title="Some clusterings cannot be shown",
        icon=":material/history:",
    )
if not entries:
    st.info(
        "Create one with `uv run autotrace-ai cluster --dataset <name>`. It needs a dataset with "
        "enough failures; the sample data is too small.",
        title="No clustering in this data source",
        icon=":material/scatter_plot:",
    )
    st.stop()

with st.container(horizontal=True):
    datasets = sorted({e.dataset for e in entries}, reverse=True)
    dataset = st.selectbox("Dataset", datasets, key="cluster_dataset")
    available = {e.label: e.result for e in entries if e.dataset == dataset}
    approach = st.selectbox("Approach", list(available), key="cluster_approach")
    result = available[approach]
    profiles = {p.cluster_id: p for p in result.profiles}
    selected = st.selectbox(
        "Highlighted cluster",
        sorted(profiles, key=lambda c: (c == -1, c)),
        format_func=lambda c: f"{charts.cluster_name(c)}, {profiles[c].run_count} runs",
        key=f"cluster_{dataset}_{approach}",
    )

embedding, profile, traces, comparison = st.tabs(
    ["Embedding", "Cluster profiles", "Representative runs", "Compare approaches"]
)
with embedding:
    ui.chart(
        charts.cluster_figure(result, selected),
        "cluster_embedding",
        f"{len(result.assignments)} failed runs in the first two principal components",
    )
    settings = result.metadata.selected_parameters
    st.caption(
        "Selected settings: "
        + ", ".join(
            f"{k} = {v:.3g}" if isinstance(v, float) else f"{k} = {v}" for k, v in settings.items()
        )
    )
with profile:
    st.dataframe(
        pd.DataFrame(
            [
                {
                    "Cluster": charts.cluster_name(p.cluster_id),
                    "Runs": p.run_count,
                    "Representative run": p.representative_run_id,
                }
                for p in result.profiles
            ]
        ),
        hide_index=True,
    )
    st.markdown("**Mean of each feature per cluster**")
    wanted = st.text_input("Feature name contains", key="feature_filter")
    means = pd.DataFrame(
        {charts.cluster_name(p.cluster_id): p.feature_mean for p in result.profiles}
    )
    st.dataframe(means[means.index.str.contains(wanted, regex=False)].round(3))
    st.caption("Units are part of the feature names. Definitions: `docs/feature_catalog.md`.")
with traces:
    clusters = st.multiselect(
        "Clusters to compare (at most 3)",
        [c for c in profiles if c != -1],
        default=[selected] if selected != -1 else [],
        format_func=charts.cluster_name,
        max_selections=3,
        key=f"traces_{dataset}_{approach}_{selected}",
    )
    curves = []
    for cluster_id in clusters:
        run_id = profiles[cluster_id].representative_run_id
        record = data.run_record(store.root, run_id)
        if record.result is not None:
            name = f"{charts.cluster_name(cluster_id)}: {run_id}"
            curves.append((name, data.telemetry_frame(record.result)))
    if curves:
        st.caption(f"The run nearest to the centre of each cluster. {ui.OBSERVED_NOTE}")
        ui.chart(
            charts.telemetry_figure(curves),
            "cluster_traces",
            "Telemetry of the representative runs",
        )
        inspect = st.selectbox(
            "Look into a representative run", [profiles[c].representative_run_id for c in clusters]
        )
        if st.button("Select this run in the other labs", key="use_representative"):
            st.session_state["selected_run"] = inspect
            for key in ("explorer_run", "counterfactual_run", "minimizer_run"):
                st.session_state.pop(key, None)
            st.toast(f"{inspect} is selected.")
    else:
        st.info("Choose a cluster.", icon=":material/timeline:")
with comparison:
    st.dataframe(
        pd.DataFrame(
            [
                {
                    "Approach": label,
                    "Runs": len(r.assignments),
                    "Clusters": sum(not p.noise for p in r.profiles),
                    "Noise": sum(a.noise for a in r.assignments),
                    "Stability": r.metadata.selected_parameters.get("cluster_stability"),
                }
                for label, r in available.items()
            ]
        ),
        hide_index=True,
    )
    st.caption(
        "K-Means assigns held-out failures only; HDBSCAN clusters all failures together. How the "
        "clusters relate to hidden fault labels is under Benchmarks and Reports."
    )
    others = [label for label in available if label != approach]
    if others:
        other = st.selectbox("Compare with", others, key="compare_with")
        second = {a.run_id: a.cluster_id for a in available[other].assignments}
        pairs = pd.DataFrame(
            [
                (charts.cluster_name(a.cluster_id), charts.cluster_name(second[a.run_id]))
                for a in result.assignments
                if a.run_id in second
            ],
            columns=[approach, other],
        )
        st.markdown(f"**Runs that both approaches assigned: {len(pairs)}**")
        st.dataframe(pd.crosstab(pairs[approach], pairs[other]))
