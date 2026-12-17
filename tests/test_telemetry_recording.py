"""Tests of the telemetry table built from real runs, its metadata and its plot."""

from pathlib import Path

import pytest

from autotrace_ai.ground_truth import TelemetryRow, TelemetryTable
from autotrace_ai.ground_truth.telemetry import GROUND_TRUTH, PUBLIC
from autotrace_ai.safety.evaluator import evaluate_run
from autotrace_ai.telemetry.metadata import RECORDED_DEPENDENCIES, dependency_versions
from autotrace_ai.telemetry.recording import build_telemetry
from tests.safety_runs import RecordedRun, recorded_run

PROMPT_SIGNALS = {
    "timestamp": ["time_s"],
    "ego and target positions": ["ego_position_m", "target_position_m"],
    "ego and target velocities": ["ego_speed_mps", "target_speed_mps"],
    "true and observed relative distance": ["true_distance_m", "observed_distance_m"],
    "true and observed relative velocity": [
        "true_relative_velocity_mps",
        "observed_relative_velocity_mps",
    ],
    "requested and actual acceleration": [
        "requested_acceleration_mps2",
        "ego_acceleration_mps2",
    ],
    "controller state": ["controller_state"],
    "AEB activation": ["aeb_active"],
    "collision events": ["collision", "collision_actor_id"],
    "scenario events": ["events_started"],
}


def telemetry(name: str, fault: str = "nominal", *, with_signals: bool = True) -> TelemetryTable:
    run = recorded_run(name, fault)
    signals = run.outcome.signals if with_signals else None
    return build_telemetry(run.scenario, run.result, run.outcome.trace, signals)


def test_every_requested_signal_is_recorded() -> None:
    fields = set(TelemetryRow.model_fields)
    for signal, names in PROMPT_SIGNALS.items():
        assert set(names) <= fields, signal


def test_every_signal_documents_its_tier_and_availability() -> None:
    for name, field in TelemetryRow.model_fields.items():
        extra = field.json_schema_extra
        assert isinstance(extra, dict), name
        assert extra["tier"] in (PUBLIC, GROUND_TRUTH), name
        assert extra["availability"], name
        assert field.description, name


def test_true_values_are_never_marked_public() -> None:
    for name, field in TelemetryRow.model_fields.items():
        extra = field.json_schema_extra
        assert isinstance(extra, dict)
        if name.startswith(("true_", "target_", "ideal_", "applied_", "collision")):
            assert extra["tier"] == GROUND_TRUTH, name


def test_rows_are_sampled_at_the_control_rate() -> None:
    table = telemetry("emergency_braking")
    assert table.sampling_period_s == 0.1
    assert len(table.rows) == 201  # 0 s to 20 s inclusive
    intervals = [b.time_s - a.time_s for a, b in zip(table.rows, table.rows[1:], strict=False)]
    assert all(interval == pytest.approx(0.1) for interval in intervals)


def test_a_collision_ends_the_table_at_the_physics_step() -> None:
    table = telemetry("cut_in_close")
    last = table.rows[-1]
    assert (last.collision, last.collision_actor_id) == (True, "cut_in_vehicle")
    assert last.time_s == pytest.approx(6.05)
    assert last.time_s - table.rows[-2].time_s == pytest.approx(0.05)
    assert not any(row.collision for row in table.rows[:-1])


def test_nominal_observation_equals_the_ideal_sensor_and_the_command_is_applied() -> None:
    for row in telemetry("emergency_braking").rows:
        assert row.observed_distance_m == row.ideal_distance_m
        assert row.observed_relative_velocity_mps == row.ideal_relative_velocity_mps
        assert row.applied_acceleration_mps2 == row.requested_acceleration_mps2


def test_true_distance_equals_the_ideal_gap_while_the_lead_keeps_its_lane() -> None:
    for row in telemetry("emergency_braking").rows:
        assert row.target_id == "lead"
        assert row.true_distance_m == pytest.approx(row.ideal_distance_m, abs=1e-9)
        assert row.true_relative_velocity_mps == pytest.approx(row.ideal_relative_velocity_mps)


def test_a_distance_bias_shows_as_observed_minus_ideal() -> None:
    rows = telemetry("stop_and_go", "distance_observation_bias").rows
    biased = [r for r in rows if r.ideal_distance_m is not None and r.observed_distance_m]
    assert biased
    for row in biased:
        assert row.ideal_distance_m is not None and row.observed_distance_m is not None
        assert row.observed_distance_m == pytest.approx(min(row.ideal_distance_m + 8.0, 500.0))


def test_a_braking_delay_shows_as_applied_different_from_requested() -> None:
    rows = telemetry("emergency_braking", "braking_response_delay_severe").rows
    assert any(r.applied_acceleration_mps2 != r.requested_acceleration_mps2 for r in rows)


def test_without_signals_the_ideal_and_applied_columns_are_null() -> None:
    for row in telemetry("emergency_braking", with_signals=False).rows:
        assert row.ideal_distance_m is None
        assert row.applied_acceleration_mps2 is None


def test_scenario_events_are_recorded_when_they_start() -> None:
    rows = telemetry("emergency_braking").rows
    started = [row for row in rows if row.events_started]
    assert len(started) == 1
    assert started[0].time_s == pytest.approx(5.0)
    assert started[0].events_started == ("lead:speed_change",)
    stop_and_go = recorded_run("stop_and_go").scenario
    labels = [e for r in telemetry("stop_and_go").rows for e in r.events_started]
    assert len(labels) == len(stop_and_go.events)


def test_the_cut_in_vehicle_becomes_the_target_no_later_than_the_lane_sensor_sees_it() -> None:
    rows = telemetry("cut_in").rows
    first_target = next(r.time_s for r in rows if r.target_id == "cut_in_vehicle")
    first_lead = next(r.time_s for r in rows if r.ideal_distance_m is not None)
    assert first_target <= first_lead
    assert first_target > 4.0  # the lane change starts at 4 s, in the adjacent lane


def test_background_traffic_in_other_lanes_is_never_the_target() -> None:
    targets = {row.target_id for row in telemetry("emergency_braking_traffic").rows}
    assert targets == {"lead"}


def test_recording_is_deterministic() -> None:
    assert telemetry("cut_in") == telemetry("cut_in")


def test_run_metadata_records_versions_and_identity(tmp_path: Path) -> None:
    run: RecordedRun = recorded_run("emergency_braking")
    metadata = run.result.metadata
    assert metadata.scenario_hash == run.scenario.scenario_hash()
    assert metadata.seed == 42
    assert metadata.backend_name == "highway-env"
    assert set(RECORDED_DEPENDENCIES) | {"python"} == set(metadata.dependency_versions)
    assert dependency_versions()["highway-env"].startswith("1.12")


def test_trace_plot_is_written(tmp_path: Path) -> None:
    from autotrace_ai.telemetry.plots import plot_telemetry

    for name, fault in (("emergency_braking", "nominal"), ("cut_in_close", "nominal")):
        run = recorded_run(name, fault)
        table, evaluation = evaluate_run(
            run.scenario, run.result, run.outcome.trace, run.outcome.signals
        )
        assert table is not None
        path = tmp_path / f"{name}.png"
        plot_telemetry(
            table,
            path,
            title=name,
            evaluation=evaluation,
            requirements=run.scenario.safety_requirements,
        )
        assert path.read_bytes()[:8] == b"\x89PNG\r\n\x1a\n"
