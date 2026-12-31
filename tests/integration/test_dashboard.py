"""The dashboard's pages and workbench, with the sample store and real simulations."""

import json
import shutil
import time
from collections.abc import Iterator
from pathlib import Path
from typing import Any

import pandas as pd
import pytest
import streamlit as st
from streamlit.testing.v1 import AppTest

from autotrace_ai.dashboard import data
from autotrace_ai.dashboard.data import Workspace
from autotrace_ai.dashboard.services import WorkbenchError
from autotrace_ai.dashboard.ui import job_runner
from autotrace_ai.faults import dashboard as execution
from autotrace_ai.faults.dashboard import LocalWorkbench
from autotrace_ai.ground_truth.faults import FaultType
from autotrace_ai.schemas.agent import PolicyKind
from autotrace_ai.schemas.investigation import (
    Conclusion,
    InvestigationConfig,
    InvestigationTermination,
)
from autotrace_ai.schemas.io import load_json, load_scenario
from autotrace_ai.schemas.minimization import MinimizationConfig, MinimizationStatus
from autotrace_ai.schemas.scenario import ScenarioConfig
from autotrace_ai.schemas.system import SystemVersion
from autotrace_ai.storage.public import PublicStore
from tests.conftest import REPO_ROOT

APP = REPO_ROOT / "src" / "autotrace_ai" / "faults" / "dashboard_app.py"
BLIND_PAGES = sorted(
    p.stem for p in (REPO_ROOT / "src/autotrace_ai/dashboard/app_pages").glob("*.py")
)
SAMPLE = REPO_ROOT / "datasets" / "sample"
BIASED = "r08446d99f3c43f7dd5cd"
"""Sample run whose failure a repaired distance sensor removes."""


def quiet(text: str, done: int, total: int) -> None:
    """Ignore progress."""


@pytest.fixture
def workspace(tmp_path: Path) -> Workspace:
    return Workspace(REPO_ROOT, tmp_path / "data")


@pytest.fixture
def app(workspace: Workspace, monkeypatch: pytest.MonkeyPatch) -> Iterator[AppTest]:
    monkeypatch.setenv("AUTOTRACE_ROOT", str(workspace.root))
    monkeypatch.setenv("AUTOTRACE_DATA", str(workspace.data))
    for name in ("OPENROUTER_API_KEY", "LLM_MODEL", "LLM_PROVIDER"):
        monkeypatch.delenv(name, raising=False)
    st.cache_data.clear()
    yield AppTest.from_file(str(APP), default_timeout=60)
    st.cache_data.clear()


def open_page(app: AppTest, name: str) -> AppTest:
    app.run()
    if name == "evaluation_page":
        app.switch_page("../benchmarks/evaluation_page.py").run()
    else:
        app.switch_page(f"../dashboard/app_pages/{name}.py").run()
    assert not app.exception
    return app


def finish(app: AppTest) -> AppTest:
    """Rerun, as the live fragment does, until no job is active."""
    deadline = time.monotonic() + 60.0
    while any(job.active for job in job_runner()._jobs.values()):
        assert time.monotonic() < deadline, "the job did not end"
        time.sleep(0.02)
    app.run()
    assert not app.exception
    return app


def visible_text(app: AppTest) -> str:
    """Return what a page shows, tables and figures included."""
    parts = [str(getattr(e, "value", "")) for e in app.main]
    parts += [e.value.to_csv() for e in app.dataframe]
    parts += [e.proto.spec for e in app.get("plotly_chart")]
    return "\n".join(parts)


# Pages.


@pytest.mark.parametrize("page", [*BLIND_PAGES, "evaluation_page"])
def test_every_page_opens_with_sample_data(app: AppTest, page: str) -> None:
    open_page(app, page)
    assert app.title
    assert not app.error


@pytest.mark.parametrize("page", [*BLIND_PAGES, "evaluation_page"])
def test_every_page_explains_missing_data(
    app: AppTest, page: str, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("AUTOTRACE_ROOT", str(tmp_path))
    open_page(app, page)
    if page == "evaluation_page":
        app.toggle(key="show_ground_truth").set_value(True).run()
    assert [*app.info, *app.error]
    assert not app.metric


def test_the_overview_shows_the_stored_counts(app: AppTest) -> None:
    open_page(app, "overview")
    with PublicStore(SAMPLE, read_only=True) as store:
        verdicts = pd.Series([row["verdict"] for row in store.run_index()]).value_counts()
    shown = {m.label: m.value for m in app.metric}
    assert shown["Total simulations"] == str(verdicts.sum())
    assert (shown["Pass"], shown["Fail"], shown["Invalid"]) == (
        str(verdicts["pass"]),
        str(verdicts["fail"]),
        "0",
    )
    assert any("Sample data" in str(i.proto) for i in app.info)


def test_a_simulation_from_the_page(app: AppTest, workspace: Workspace) -> None:
    open_page(app, "simulation_lab")
    app.selectbox[0].select("cut_in_close (project)").run()
    app.button(key="run_simulation").click().run()
    finish(app)
    assert "FAIL" in visible_text(app)
    assert len(app.get("plotly_chart")) == 2  # replay and telemetry
    index = data.run_index(workspace.lab_dir)
    assert index["verdict"].tolist() == ["fail"]
    # Reruns and a repeated click do not add a run.
    app.run()
    app.button(key="run_simulation").click().run()
    finish(app)
    assert len(data.run_index(workspace.lab_dir)) == 1


def test_editing_and_saving_a_scenario(app: AppTest, workspace: Workspace) -> None:
    open_page(app, "scenario_manager")
    version = app.session_state["draft_version"]
    app.text_input(key=f"name_{version}").set_value("Not valid").run()
    assert "name" in app.error[0].value
    assert not [b for b in app.button if b.key == "save_scenario"]
    app.text_input(key=f"name_{version}").set_value("my_cut_in").run()
    assert not app.error
    app.button(key="save_scenario").click().run()
    saved = load_scenario(workspace.scenarios_dir / "my_cut_in.json")
    assert saved.name == "my_cut_in"
    # The draft survives a visit to another page.
    app.switch_page("../dashboard/app_pages/overview.py").run()
    open_page(app, "scenario_manager")
    assert app.session_state["draft"]["name"] == "my_cut_in"


def test_an_invalid_import_is_explained(app: AppTest) -> None:
    open_page(app, "scenario_manager")
    app.file_uploader(key="scenario_upload").upload("x.json", b'{"name": "x"}').run()
    assert not app.exception
    assert "scenario_type" in app.error[0].value


def test_a_counterfactual_from_the_page(app: AppTest, workspace: Workspace) -> None:
    open_page(app, "counterfactual_lab")
    app.selectbox(key="counterfactual_run").select(BIASED).run()
    app.button(key="run_counterfactuals").click().run()
    finish(app)
    text = visible_text(app)
    assert "Supported contributing factor" in text
    assert "failure removed" in text
    assert len(data.saved_results(workspace.investigations_dir, "investigation.json")) == 1


def test_a_large_minimization_needs_approval(app: AppTest, workspace: Workspace) -> None:
    open_page(app, "scenario_minimizer")
    app.selectbox(key="minimizer_run").select(BIASED).run()
    assert app.button(key="run_minimization").disabled
    app.checkbox(key="minimizer_approval").check().run()
    app.button(key="run_minimization").click().run()
    finish(app)
    assert {m.label: m.value for m in app.metric}["Complexity"] == "5 → 2"


def test_a_conversation_with_the_agent(app: AppTest, workspace: Workspace) -> None:
    open_page(app, "ai_investigator")
    request = f"Investigate run {BIASED} and minimize its scenario."
    app.chat_input(key="agent_request").set_value(request).run()
    (entry,) = app.session_state["chat"]
    job = job_runner().get(entry["job"])
    assert job is not None
    deadline = time.monotonic() + 60.0
    while job.approval is None:
        assert job.active
        assert time.monotonic() < deadline
        time.sleep(0.02)
    app.run()
    app.button(key=f"approve_{job.job_id}").click().run()
    finish(app)
    text = visible_text(app)
    assert "Supported contributing factors" in text
    assert "minimize_scenario" in text
    assert len(app.chat_message) == 2


def test_the_language_model_needs_a_configuration(app: AppTest) -> None:
    open_page(app, "ai_investigator")
    app.segmented_control(key="agent_mode").set_value("Language model").run()
    assert not app.exception
    assert "LLM_MODEL is not set" in app.warning[0].value
    assert app.chat_input(key="agent_request").disabled


# Ground truth.


def test_blind_pages_show_no_hidden_label(app: AppTest, workspace: Workspace) -> None:
    """Show finished experiments on every blind page and look for the injected fault."""
    workbench = LocalWorkbench(workspace)
    workbench.investigate(SAMPLE, BIASED, InvestigationConfig(), None, quiet)
    workbench.minimize(SAMPLE, BIASED, MinimizationConfig(max_simulations=12), quiet)
    app.session_state["selected_run"] = BIASED
    words = [t.value for t in FaultType if t is not FaultType.NOMINAL]
    words += [w.replace("_", " ") for w in words] + ["F02", "bias_m"]
    app.run()
    for page in set(BLIND_PAGES) - {"benchmarks_reports"}:  # published totals name mechanisms
        open_page(app, page)
        text = visible_text(app)
        assert [w for w in words if w in text] == [], page
    open_page(app, "evaluation_page")
    assert "F02" not in visible_text(app)  # hidden until asked for
    app.toggle(key="show_ground_truth").set_value(True).run()
    assert "F02 distance observation bias" in visible_text(app)


# The workbench.


def system(workspace: Workspace, name: str) -> SystemVersion:
    return load_json(workspace.root / "configs" / "systems" / f"{name}.json", SystemVersion)


def scenario(workspace: Workspace, name: str) -> ScenarioConfig:
    return load_scenario(workspace.root / "configs" / "scenarios" / f"{name}.json")


def test_a_lab_run_is_stored_once_and_can_be_investigated(workspace: Workspace) -> None:
    workbench = LocalWorkbench(workspace)
    close = scenario(workspace, "cut_in_close")
    first = workbench.simulate(close, system(workspace, "acc_v1_0"), quiet)
    again = workbench.simulate(close, system(workspace, "acc_v1_0"), quiet)
    assert (first.reused, again.reused) == (False, True)
    assert first.observed == again.observed
    assert first.replay == again.replay
    result = first.observed.result
    assert result is not None
    ego = first.replay.tracks["ego"]
    assert ego.x_m == tuple(s.ego.position_m for s in result.samples)
    investigation = workbench.investigate(
        workspace.lab_dir, first.run_id, InvestigationConfig(), None, quiet
    )
    assert investigation.reproduced
    assert investigation.conclusion is Conclusion.SCENARIO_DIFFICULTY
    record = workbench.ask(
        workspace.lab_dir,
        f"Describe run {first.run_id}",
        PolicyKind.DETERMINISTIC,
        5,
        quiet,
        lambda _: False,
    )
    assert record.selected_run_id == first.run_id


def test_chosen_interventions_only(workspace: Workspace, monkeypatch: pytest.MonkeyPatch) -> None:
    workbench = LocalWorkbench(workspace)
    before = {p: p.read_bytes() for p in SAMPLE.rglob("*") if p.is_file()}
    config = InvestigationConfig()
    chosen = workbench.investigate(SAMPLE, BIASED, config, ["h1"], quiet)
    assert [f.tested for f in chosen.findings].count(True) == 1
    assert chosen.simulations_used == 2
    assert chosen.termination is InvestigationTermination.STOPPED_BY_CALLER
    everything = workbench.investigate(SAMPLE, BIASED, config, None, quiet)
    assert all(f.tested for f in everything.findings)
    assert len(data.saved_results(workspace.investigations_dir, "investigation.json")) == 2
    assert {p: p.read_bytes() for p in SAMPLE.rglob("*") if p.is_file()} == before

    def no_simulation(*_: Any, **__: Any) -> None:
        raise AssertionError("a stored result must not be simulated again")

    monkeypatch.setattr(execution, "run_investigation", no_simulation)
    assert workbench.investigate(SAMPLE, BIASED, config, ["h1"], quiet) == chosen
    assert workbench.investigate(SAMPLE, BIASED, config, None, quiet) == everything


def test_requests_that_are_not_possible(workspace: Workspace) -> None:
    workbench = LocalWorkbench(workspace)
    with pytest.raises(WorkbenchError, match="holds no run"):
        workbench.investigate(SAMPLE, "rmissing", InvestigationConfig(), None, quiet)
    passed = data.run_index(SAMPLE).query("verdict == 'pass'")["run_id"].iloc[0]
    with pytest.raises(WorkbenchError, match="Only failed runs"):
        workbench.minimize(SAMPLE, passed, MinimizationConfig(), quiet)
    with pytest.raises(WorkbenchError, match="not a stored laboratory run"):
        workbench.lab_run("lab-x")
    infeasible = scenario(workspace, "cut_in").model_dump(mode="json")
    infeasible["ego"]["initial_position_m"] = 0.0
    with pytest.raises(WorkbenchError, match="not feasible"):
        workbench.simulate(
            ScenarioConfig.model_validate(infeasible), system(workspace, "acc_v1_0"), quiet
        )
    assert not workspace.stores()[-1].lab


def test_minimization_and_regression_report_progress(workspace: Workspace) -> None:
    workbench = LocalWorkbench(workspace)
    seen: list[tuple[int, int]] = []

    def progress(_: str, done: int, total: int) -> None:
        seen.append((done, total))

    result = workbench.minimize(SAMPLE, BIASED, MinimizationConfig(max_simulations=2), progress)
    assert result.status is MinimizationStatus.INCOMPLETE_BUDGET
    assert seen == [(0, 2), (1, 2)]
    report = workbench.run_regression(system(workspace, "acc_v1_2"), None, progress)
    assert report.accepted
    (saved,) = data.saved_results(workspace.regression_dir, "regression.json")
    assert saved.record == report


# Stored data.


def test_a_changed_store_is_read_again(workspace: Workspace) -> None:
    workbench = LocalWorkbench(workspace)
    reference = system(workspace, "acc_v1_0")
    workbench.simulate(scenario(workspace, "cut_in"), reference, quiet)
    assert len(data.run_index(workspace.lab_dir)) == 1
    workbench.simulate(scenario(workspace, "cut_in_close"), reference, quiet)
    assert len(data.run_index(workspace.lab_dir)) == 2


def test_an_invalid_result_file_is_not_shown(workspace: Workspace) -> None:
    LocalWorkbench(workspace).investigate(SAMPLE, BIASED, InvestigationConfig(), None, quiet)
    folder = workspace.investigations_dir
    (saved,) = data.saved_results(folder, "investigation.json")
    path = saved.root / "public" / "investigation.json"
    content = json.loads(path.read_text(encoding="utf-8"))
    content["conclusion"] = "inconclusive"  # does not follow from the findings
    path.write_text(json.dumps(content), encoding="utf-8")
    assert data.saved_results(folder, "investigation.json") == []
    shutil.rmtree(saved.root)


def test_the_run_index_agrees_with_the_store() -> None:
    with PublicStore(SAMPLE, read_only=True) as store:
        rows = store.run_index()
        assert sorted(row["run_id"] for row in rows) == store.run_ids()
        for row in rows:
            signature = store.load_signature(row["run_id"])
            assert row["failure_mode"] == (None if signature is None else signature.failure_mode)
            assert (row["verdict"] == "fail") == (signature is not None)
