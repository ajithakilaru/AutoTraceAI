"""Headless execution and optional RGB rendering."""

import subprocess
import sys
from collections.abc import Iterator

import numpy as np
import pytest

from autotrace_ai.schemas import ControllerAction, load_scenario
from autotrace_ai.simulation.errors import SimulationError
from autotrace_ai.simulation.highway_env_backend import (
    ACTOR_COLOR,
    EGO_COLOR,
    HighwayEnvBackend,
    RenderMode,
)
from tests.conftest import REPO_ROOT, SCENARIO_DIR


@pytest.fixture
def clean_video_driver(monkeypatch: pytest.MonkeyPatch) -> Iterator[None]:
    """Start without SDL_VIDEODRIVER and restore it afterwards."""
    monkeypatch.delenv("SDL_VIDEODRIVER", raising=False)
    yield


def test_headless_run_never_initialises_a_display() -> None:
    code = """
import pygame
from pathlib import Path
from autotrace_ai.schemas import load_scenario, ControllerAction
from autotrace_ai.simulation.highway_env_backend import (
    ACTOR_COLOR,
    EGO_COLOR,
    HighwayEnvBackend,
    RenderMode,
)
with HighwayEnvBackend() as backend:
    backend.reset(load_scenario(Path("configs/scenarios/cut_in.json")))
    for _ in range(5):
        backend.step(ControllerAction(acceleration_mps2=0.0))
print(pygame.display.get_init())
"""
    completed = subprocess.run(
        [sys.executable, "-c", code],
        capture_output=True,
        text=True,
        check=True,
        cwd=REPO_ROOT,
    )
    assert completed.stdout.strip() == "False"


def test_render_without_render_mode_fails() -> None:
    with HighwayEnvBackend() as backend:
        backend.reset(load_scenario(SCENARIO_DIR / "cut_in.json"))
        with pytest.raises(SimulationError, match="render_mode"):
            backend.render()


@pytest.mark.render
@pytest.mark.usefixtures("clean_video_driver")
def test_rgb_render_returns_a_drawn_image() -> None:
    with HighwayEnvBackend(render_mode="rgb_array") as backend:
        backend.reset(load_scenario(SCENARIO_DIR / "cut_in.json"))
        first = backend.render()
        for _ in range(10):
            backend.step(ControllerAction(acceleration_mps2=0.0))
        later = backend.render()
    assert first.shape == (200, 800, 3)
    assert first.dtype == np.uint8
    pixels = {tuple(int(c) for c in p) for p in np.unique(first.reshape(-1, 3), axis=0)}
    assert EGO_COLOR in pixels  # the ego was drawn, so the frame is not blank
    assert ACTOR_COLOR in pixels
    assert not np.array_equal(first, later)


@pytest.mark.render
def test_dummy_video_driver_is_refused(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("SDL_VIDEODRIVER", "dummy")
    with (
        HighwayEnvBackend(render_mode="rgb_array") as backend,
        pytest.raises(SimulationError, match="blank images"),
    ):
        backend.reset(load_scenario(SCENARIO_DIR / "cut_in.json"))


@pytest.mark.render
@pytest.mark.usefixtures("clean_video_driver")
def test_rendering_does_not_change_the_simulation() -> None:
    config = load_scenario(SCENARIO_DIR / "cut_in.json")
    action = ControllerAction(acceleration_mps2=0.3)
    results = []
    modes: tuple[RenderMode | None, ...] = (None, "rgb_array")
    for render_mode in modes:
        with HighwayEnvBackend(render_mode=render_mode) as backend:
            states = [backend.reset(config)]
            for _ in range(20):
                if render_mode:
                    backend.render()
                states.append(backend.step(action))
        results.append(states)
    assert results[0] == results[1]
