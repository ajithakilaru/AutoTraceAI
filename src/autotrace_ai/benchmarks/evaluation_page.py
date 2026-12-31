"""Dashboard page that compares finished investigations with the hidden truth.

It is separate from the blind pages and belongs to the benchmark evaluation: it reads the
``ground_truth`` half that an investigation left behind, after the investigation has ended.
"""

import pandas as pd
import streamlit as st

from autotrace_ai.counterfactual.report import STATUS_LABEL
from autotrace_ai.dashboard import data, ui
from autotrace_ai.faults.counterfactual import load_investigation, safety_comparison
from autotrace_ai.ground_truth.faults import FaultConfig, FaultType
from autotrace_ai.schemas.agent import subject_of
from autotrace_ai.schemas.diagnosis import Mechanism
from autotrace_ai.training.diagnosis import mechanism_of


def _describe(fault: FaultConfig) -> str:
    if fault.fault_type is FaultType.NOMINAL:
        return "none"
    size = f"{fault.bias_m:+g} m" if fault.bias_m is not None else f"{fault.delay_s:g} s"
    return (
        f"{fault.fault_type.code} {ui.words(fault.fault_type.value)}, {size}, active from "
        f"{fault.activation_time_s:g} s"
    )


ui.header(
    "Ground-truth Evaluation",
    "Compares finished investigations with the injected faults and the true safety metrics.",
)
st.warning(
    "This page shows hidden labels. The other pages and the AI Investigator never read them. "
    "Do not use it to choose interventions.",
    title="For benchmark evaluation only",
    icon=":material/visibility:",
)
if not st.toggle("Show ground truth", key="show_ground_truth"):
    st.stop()
folder = ui.context().workspace.investigations_dir
results = data.saved_results(folder, "investigation.json")
if not results:
    st.info(
        "Run an investigation in the Counterfactual Lab first.",
        title="Nothing to evaluate yet",
        icon=":material/science:",
    )
    st.stop()

pairs = [(saved, load_investigation(saved.root)[1]) for saved in results]
st.subheader("All stored investigations")
st.dataframe(
    pd.DataFrame(
        [
            {
                "Run": saved.record.original.run_id,
                "Injected fault": "; ".join(_describe(f) for f in hidden.setup.faults),
                "Supported by the evidence": ", ".join(
                    subject_of(h)
                    for h, f in zip(saved.record.hypotheses, saved.record.findings, strict=True)
                    if STATUS_LABEL[f.status] == "SUPPORTED"
                )
                or "nothing",
                "Tests run": sum(f.tested for f in saved.record.findings),
            }
            for saved, hidden in pairs
        ]
    ),
    hide_index=True,
)
st.caption(
    "An injected fault need not cause a failure. A difference between the two columns is "
    "therefore not automatically a wrong finding. A few investigations are no benchmark; "
    "measured scores are under Benchmarks and Reports."
)

index = st.selectbox(
    "Investigation",
    range(len(pairs)),
    format_func=lambda i: (
        f"{pairs[i][0].record.created_at_utc:%Y-%m-%d %H:%M} UTC, "
        f"{pairs[i][0].record.original.run_id}"
    ),
    key="evaluated",
)
saved, hidden = pairs[index]
faulty = {mechanism_of(f.fault_type) for f in hidden.setup.faults} - {Mechanism.NO_COMPONENT}
st.dataframe(
    pd.DataFrame(
        [
            {
                "Hypothesis": f"{h.hypothesis_id}: {subject_of(h)}",
                "Status from the evidence": STATUS_LABEL[f.status].replace("_", " ").lower(),
                "Fault injected there": (
                    "-"
                    if not h.components
                    else "yes"
                    if any(Mechanism(c.value) in faulty for c in h.components)
                    else "no"
                ),
            }
            for h, f in zip(saved.record.hypotheses, saved.record.findings, strict=True)
        ]
    ),
    hide_index=True,
)
st.subheader("True safety metrics")
st.markdown(safety_comparison(saved.record, hidden))
