"""Anchor events and event-aligned windows."""

import math

import numpy as np
import pytest

from autotrace_ai.ml.events import anchor_event, event_window, window_grid
from autotrace_ai.schemas.io import load_json
from autotrace_ai.schemas.scenario import ScenarioConfig, SpeedChangeEvent
from tests.conftest import SCENARIO_DIR
from tests.ml_helpers import make_signals


def scenario(name: str) -> ScenarioConfig:
    return load_json(SCENARIO_DIR / f"{name}.json", ScenarioConfig)


@pytest.mark.parametrize(
    ("name", "kind", "actor"),
    [
        ("emergency_braking", "braking", "lead"),
        ("stop_and_go", "braking", "lead"),
        ("cut_in", "cut_in", "cut_in_vehicle"),
        ("emergency_braking_traffic", "braking", "lead"),
        ("cut_in_traffic", "cut_in", "cut_in_vehicle"),
    ],
)
def test_every_scenario_type_has_its_anchor(name: str, kind: str, actor: str) -> None:
    config = scenario(name)
    anchor = anchor_event(config)
    assert anchor is not None
    assert (anchor.kind, anchor.actor_id) == (kind, actor)
    assert anchor.time_s in {event.start_time_s for event in config.events}


def test_background_traffic_never_anchors() -> None:
    config = scenario("emergency_braking_traffic")
    anchor = anchor_event(config)
    background = {actor.actor_id for actor in config.actors if actor.background}
    assert background, "the example scenario has background traffic"
    assert anchor is not None and anchor.actor_id not in background


def test_an_earlier_background_event_does_not_move_the_anchor() -> None:
    config = scenario("cut_in_traffic")
    expected = anchor_event(config)
    other = next(actor for actor in config.actors if actor.background)
    braking = SpeedChangeEvent(
        actor_id=other.actor_id,
        start_time_s=0.1,
        target_speed_mps=other.vehicle.initial_speed_mps / 2,
        acceleration_mps2=3.0,
    )
    events = tuple(sorted((braking, *config.events), key=lambda event: event.start_time_s))
    assert anchor_event(config.model_copy(update={"events": events})) == expected


def test_a_speed_increase_is_not_an_anchor() -> None:
    config = scenario("emergency_braking")
    lead = next(actor for actor in config.actors if actor.actor_id == "lead")
    faster = SpeedChangeEvent(
        actor_id="lead",
        start_time_s=1.0,
        target_speed_mps=lead.vehicle.initial_speed_mps + 2.0,
        acceleration_mps2=1.0,
    )
    # model_copy skips validation: the scenario-type rule would reject this script.
    assert anchor_event(config.model_copy(update={"events": (faster,)})) is None


def test_window_grid_is_symmetric_in_steps() -> None:
    grid = window_grid(0.1, 2.0, 6.0)
    assert len(grid) == 81
    assert grid[0] == pytest.approx(-2.0) and grid[-1] == pytest.approx(6.0)
    assert grid[20] == 0.0


def test_window_aligns_samples_on_the_anchor() -> None:
    signals = make_signals(n=100, speed=[float(k) for k in range(100)])
    window = event_window(signals, 3.0, 0.1, before_s=1.0, after_s=1.0)
    assert window.present.all()
    assert window.channels["ego_speed_mps"].tolist() == pytest.approx(list(range(20, 41)))
    assert not window.ended_in_window and window.coverage == 1.0


def test_an_early_end_leaves_the_rest_of_the_window_missing() -> None:
    # A collision run: 30 regular samples and a last one half a period later.
    times = [k * 0.1 for k in range(30)] + [2.95]
    signals = make_signals(n=31, time_s=times, speed=10.0)
    window = event_window(signals, 2.0, 0.1, before_s=1.0, after_s=2.0)
    assert window.ended_in_window
    present = window.offset_s[window.present]
    assert present.min() == pytest.approx(-1.0) and present.max() == pytest.approx(0.9)
    assert np.isnan(window.channels["ego_speed_mps"][~window.present]).all()
    assert window.coverage == pytest.approx(20 / 31)


def test_a_window_before_the_run_start_is_missing_there() -> None:
    signals = make_signals(n=50)
    window = event_window(signals, 0.5, 0.1, before_s=1.0, after_s=1.0)
    assert not window.present[:5].any() and window.present[5:].all()


def test_missing_lead_values_stay_missing_in_the_window() -> None:
    signals = make_signals(n=50, distance=[None] * 25 + [30.0] * 25)
    window = event_window(signals, 2.5, 0.1, before_s=0.5, after_s=0.5)
    distance = window.channels["lead_distance_m"]
    assert window.present.all()
    assert math.isnan(distance[0]) and distance[-1] == 30.0
