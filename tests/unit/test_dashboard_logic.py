"""Dashboard logic without a page: jobs, scenario editing, report tables and figures."""

import threading
import time
from collections.abc import Callable
from typing import Any

import pandas as pd
import pytest

from autotrace_ai.dashboard import charts, markdown, scenarios
from autotrace_ai.dashboard.jobs import (
    APPROVAL_LIMIT,
    HARD_LIMIT,
    MAX_ACTIVE_JOBS,
    Job,
    JobRefusedError,
    JobRunner,
    JobStatus,
)
from autotrace_ai.dashboard.services import Replay, VehicleTrack, WorkbenchError
from autotrace_ai.schemas.agent import ApprovalRequest, ToolCall, ToolName
from autotrace_ai.schemas.io import load_scenario, to_json
from autotrace_ai.schemas.scenario import ScenarioConfig
from tests.conftest import REPO_ROOT

SCENARIOS = sorted((REPO_ROOT / "configs" / "scenarios").glob("*.json"))


def wait_until(condition: Callable[[], bool]) -> None:
    deadline = time.monotonic() + 10.0
    while not condition():
        assert time.monotonic() < deadline, "timed out"
        time.sleep(0.005)


# Jobs.


def test_the_same_request_is_not_started_twice() -> None:
    runner, release, calls = JobRunner(), threading.Event(), []

    def work(job: Job) -> str:
        calls.append(job.job_id)
        release.wait(10)
        return "done"

    first = runner.submit("simulate", "a", "same", work, simulations=1)
    again = runner.submit("simulate", "a", "same", work, simulations=1)
    other = runner.submit("simulate", "a", "different", work, simulations=1)
    assert again is first
    assert other is not first
    release.set()
    wait_until(lambda: not other.active)
    assert calls == [first.job_id, other.job_id]
    assert first.result == "done"
    # Once it has ended, asking again is a new, deliberate request.
    assert runner.submit("simulate", "a", "same", work, simulations=1) is not first


def test_large_jobs_need_approval_and_have_a_hard_limit() -> None:
    runner = JobRunner()
    with pytest.raises(JobRefusedError, match="need your approval"):
        runner.submit("m", "m", "x", lambda _: None, simulations=APPROVAL_LIMIT + 1)
    with pytest.raises(JobRefusedError, match="limit of 100"):
        runner.submit("m", "m", "x", lambda _: None, simulations=HARD_LIMIT + 1, approved=True)
    job = runner.submit("m", "m", "x", lambda _: 1, simulations=HARD_LIMIT, approved=True)
    wait_until(lambda: job.status is JobStatus.DONE)


def test_the_queue_is_bounded() -> None:
    runner, release = JobRunner(), threading.Event()
    for number in range(MAX_ACTIVE_JOBS):
        runner.submit("s", "s", str(number), lambda _: release.wait(10), simulations=1)
    with pytest.raises(JobRefusedError, match="waiting already"):
        runner.submit("s", "s", "one more", lambda _: None, simulations=1)
    release.set()


def test_errors_are_shown_without_internal_details() -> None:
    def fails(error: Exception) -> Job:
        def work(_: Job) -> None:
            raise error

        job = JobRunner().submit("s", "s", "x", work, simulations=1)
        wait_until(lambda: not job.active)
        return job

    expected = fails(WorkbenchError("The store holds no run abc."))
    assert expected.status is JobStatus.FAILED
    assert expected.error == "The store holds no run abc."
    unexpected = fails(ValueError("bias_m=8 in C:/private"))
    assert "ValueError" in unexpected.error
    assert "bias_m" not in unexpected.error
    assert "private" not in unexpected.error


@pytest.mark.parametrize("answer", [True, False])
def test_a_job_waits_for_an_approval(answer: bool) -> None:
    request = ApprovalRequest(
        call=ToolCall(tool=ToolName.MINIMIZE_SCENARIO),
        max_simulations=12,
        remaining_simulations=20,
        reason="many",
    )
    job = JobRunner().submit("agent", "a", "x", lambda job: job.ask(request), simulations=1)
    wait_until(lambda: job.approval is not None)
    assert job.status is JobStatus.WAITING
    job.answer(answer)
    wait_until(lambda: not job.active)
    assert job.result is answer


# Scenario editing.


def edited(scenario: ScenarioConfig) -> dict[str, Any]:
    """Take a scenario through the tables, unchanged."""
    data = scenario.model_dump(mode="json")
    general = {
        n: data[n] for n in ("name", "description", "scenario_type", "lane_count", "lane_width_m")
    }
    return scenarios.assemble(
        {**general, "simulation": data["simulation"]},
        scenarios.vehicle_table(data),
        scenarios.event_table(data),
        scenarios.requirement_table(data),
        data["controller"],
        scenarios.parameter_table(data),
    )


@pytest.mark.parametrize("path", SCENARIOS, ids=lambda p: p.stem)
def test_editing_without_a_change_keeps_the_scenario(path: Any) -> None:
    original = load_scenario(path)
    scenario, problems = scenarios.validate(edited(original))
    assert problems == []
    assert scenario == original
    assert scenario.scenario_hash() == original.scenario_hash()


def test_every_problem_is_reported_with_its_place() -> None:
    data = edited(load_scenario(SCENARIOS[0]))
    data["ego"]["initial_speed_mps"] = -1.0
    del data["actors"][0]["actor_id"]
    scenario, problems = scenarios.validate(data)
    assert scenario is None
    assert {where for where, _ in problems} == {
        "ego > initial_speed_mps",
        "actors > 0 > actor_id",
    }


def test_an_infeasible_scenario_is_reported() -> None:
    data = edited(load_scenario(REPO_ROOT / "configs/scenarios/cut_in.json"))
    data["ego"]["initial_position_m"] = 0.0
    scenario, problems = scenarios.validate(data)
    assert scenario is not None
    assert [where for where, _ in problems] == ["feasibility"]


def test_empty_rows_and_unknown_metrics() -> None:
    scenario = load_scenario(SCENARIOS[0])
    data = scenario.model_dump(mode="json")
    table = scenarios.requirement_table(data)
    table = pd.concat([table, pd.DataFrame([{"metric": None}])], ignore_index=True)
    data = scenarios.assemble(
        {}, scenarios.vehicle_table(data), scenarios.event_table(data), table,
        data["controller"], scenarios.parameter_table(data),
    )  # fmt: skip
    assert len(data["safety_requirements"]) == len(scenario.safety_requirements)
    data["safety_requirements"][0]["metric"] = "comfort"
    assert scenarios.validate(data)[0] is None


def test_parse() -> None:
    scenario = load_scenario(SCENARIOS[0])
    assert scenarios.parse(to_json(scenario)) == (scenario, [])
    parsed, problems = scenarios.parse("{")
    assert parsed is None
    assert problems[0][0] == "file"
    assert scenarios.parse("[]")[0] is None


# Report tables.


def test_tables_and_intervals_of_the_committed_benchmarks() -> None:
    text = (REPO_ROOT / "benchmarks" / "strategy_results.md").read_text(encoding="utf-8")
    fresh = next(t for t in markdown.tables(text) if t.section.startswith("1."))
    points = markdown.intervals(fresh, "Mean tests")
    assert points is not None
    labels, values, ranges = points
    row = labels.index("ml_outcome")
    assert (
        f"| `ml_outcome` | {values[row]:.2f} | {ranges[row][0]:.2f} to {ranges[row][1]:.2f} |"
        in text
    )
    assert all(low <= value <= high for value, (low, high) in zip(values, ranges, strict=True))
    text = (REPO_ROOT / "benchmarks" / "diagnosis_results.md").read_text(encoding="utf-8")
    points = markdown.intervals(markdown.tables(text)[0], "First correct")
    assert points is not None
    assert points[0][0] == "supervised, all failures"


def test_a_table_without_intervals_gives_no_chart() -> None:
    (table,) = markdown.tables("# A\n\n| x | y |\n|---|---|\n| 1 | 2 |\n\ntext | no table\n")
    assert (table.section, table.columns, table.rows) == ("A", ["x", "y"], [["1", "2"]])
    assert markdown.intervals(table, "x") is None
    unreadable = markdown.Table("A", ["m", "x", "95% interval"], [["a", "n/a", "n/a"]])
    assert markdown.intervals(unreadable, "x") is None


# Figures.


def replay(steps: int, collision: bool) -> Replay:
    def track(offset: float) -> VehicleTrack:
        return VehicleTrack(
            length_m=5.0,
            width_m=2.0,
            x_m=tuple(offset + i for i in range(steps)),
            y_m=(0.0,) * steps,
            heading_rad=(0.0,) * steps,
            speed_mps=(10.0,) * steps,
        )

    return Replay(
        times_s=tuple(i * 0.1 for i in range(steps)),
        tracks={"ego": track(10.0), "lead": track(30.0)},
        lane_count=2,
        lane_width_m=3.5,
        collision_time_s=(steps - 1) * 0.1 if collision else None,
    )


def test_the_replay_draws_recorded_positions_in_bounded_frames() -> None:
    figure = charts.road_figure(replay(1001, collision=True))
    assert len(figure.frames) <= charts.MAX_REPLAY_FRAMES + 2
    last = figure.frames[-1]
    assert last.name == "100.00"
    ego = last.data[0]
    assert (min(ego.x), max(ego.x)) == (1007.5, 1012.5)
    assert (min(ego.y), max(ego.y)) == (-1.0, 1.0)
    assert ego.fillcolor == charts.VERDICT_COLORS["fail"]
    assert figure.frames[0].data[0].fillcolor == charts.BLUE


def test_state_durations_cover_the_run() -> None:
    frame = pd.DataFrame(
        {"time_s": [0.0, 0.1, 0.2, 0.3], "controller_state": ["following"] * 2 + ["stopped"] * 2}
    )
    table = charts.state_durations(frame)
    assert table["State"].tolist() == ["following", "stopped"]
    assert table["Duration (s)"].sum() == pytest.approx(0.3)
