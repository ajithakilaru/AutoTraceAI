"""Command-line interface: ``autotrace-ai <command>``.

Commands:

* ``simulate``: run one scenario headless in HighwayEnv with a test controller and
  print a summary. Optionally write an animated GIF of the run.

Exit codes: 0 when the simulation ran (a collision is a valid outcome), 1 when the
simulator failed, 2 for invalid input.
"""

import argparse
import sys
import time
from collections.abc import Sequence
from pathlib import Path

import numpy as np
from numpy.typing import NDArray
from pydantic import ValidationError

from autotrace_ai.ground_truth.reference import WorldState
from autotrace_ai.interfaces.blind import DrivingController
from autotrace_ai.schemas.io import load_scenario
from autotrace_ai.schemas.scenario import ScenarioConfig
from autotrace_ai.simulation.controllers import (
    ConstantAccelerationController,
    SimpleAdaptiveCruiseController,
)
from autotrace_ai.simulation.errors import SimulationError
from autotrace_ai.simulation.highway_env_backend import HighwayEnvBackend, RenderMode
from autotrace_ai.simulation.observation import IdealLeadObservationProcessor
from autotrace_ai.simulation.runner import RunOutcome, run_scenario

EXIT_OK = 0
EXIT_SIMULATION_FAILED = 1
EXIT_INVALID_INPUT = 2


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="autotrace-ai", description=__doc__.splitlines()[0])
    commands = parser.add_subparsers(dest="command", required=True)
    simulate = commands.add_parser(
        "simulate",
        help="run one scenario headless in HighwayEnv",
        description="Run one scenario headless in HighwayEnv with a simulation-only test "
        "controller. No fault is injected and no safety metrics are computed.",
    )
    simulate.add_argument("scenario", type=Path, help="scenario JSON file")
    simulate.add_argument(
        "--controller",
        choices=("acc", "constant"),
        default="acc",
        help="acc: simple adaptive cruise from the scenario's controller settings; "
        "constant: open-loop constant acceleration (default: acc)",
    )
    simulate.add_argument(
        "--acceleration-mps2",
        type=float,
        default=0.0,
        help="command for --controller constant, in m/s² (default: 0)",
    )
    simulate.add_argument("--seed", type=int, help="override the scenario seed")
    simulate.add_argument("--gif", type=Path, help="write an animated GIF of the run here")
    simulate.add_argument(
        "--gif-every",
        type=int,
        default=2,
        help="render every N-th control step into the GIF (default: 2)",
    )
    return parser


def _with_seed(scenario: ScenarioConfig, seed: int) -> ScenarioConfig:
    data = scenario.model_dump(mode="json")
    data["simulation"]["seed"] = seed
    return ScenarioConfig.model_validate(data)


def _controller(args: argparse.Namespace) -> DrivingController:
    if args.controller == "constant":
        return ConstantAccelerationController(args.acceleration_mps2)
    return SimpleAdaptiveCruiseController()


def _summary(scenario: ScenarioConfig, backend: HighwayEnvBackend, outcome: RunOutcome) -> str:
    simulation = scenario.simulation
    frames = round(simulation.control_period_s / simulation.time_step_s)
    final = outcome.final_state
    if outcome.collision_time_s is not None:
        ending = f"collision at {outcome.collision_time_s:.2f} s"
    else:
        ending = f"completed at {final.time_s:.2f} s"
    lines = [
        f"scenario      : {scenario.name} ({scenario.scenario_type.value})",
        f"scenario hash : {scenario.scenario_hash()}",
        f"seed          : {simulation.seed}",
        f"backend       : {backend.name} {backend.version}",
        f"physics       : {1 / simulation.time_step_s:g} Hz "
        f"(time step {simulation.time_step_s:g} s)",
        f"control       : {1 / simulation.control_period_s:g} Hz "
        f"(period {simulation.control_period_s:g} s, {frames} physics steps per control step)",
        f"termination   : {ending}",
        f"control steps : {len(outcome.samples)} recorded states",
        f"final ego     : position {final.ego.position_m:.2f} m, "
        f"speed {final.ego.speed_mps:.2f} m/s, lane {final.ego.lane_index}",
    ]
    lines.extend(
        f"final actor   : {actor.actor_id}, position {actor.position_m:.2f} m, "
        f"speed {actor.speed_mps:.2f} m/s, lane {actor.lane_index}"
        for actor in final.actors
    )
    lines.append("note          : simulation-only test controller; no safety metrics computed")
    return "\n".join(lines)


def _write_gif(frames: list[NDArray[np.uint8]], path: Path, frame_duration_s: float) -> None:
    from PIL import Image  # imported here so that headless runs do not need it

    images = [Image.fromarray(frame) for frame in frames]
    path.parent.mkdir(parents=True, exist_ok=True)
    images[0].save(
        path,
        save_all=True,
        append_images=images[1:],
        duration=max(20, round(frame_duration_s * 1000)),
        loop=0,
    )


def _simulate(args: argparse.Namespace) -> int:
    if args.gif_every < 1:
        print("error: --gif-every must be at least 1", file=sys.stderr)
        return EXIT_INVALID_INPUT
    try:
        scenario = load_scenario(args.scenario)
        if args.seed is not None:
            scenario = _with_seed(scenario, args.seed)
        controller = _controller(args)
    except FileNotFoundError:
        print(f"error: scenario file not found: {args.scenario}", file=sys.stderr)
        return EXIT_INVALID_INPUT
    except ValidationError as exc:
        print(f"error: invalid input:\n{exc}", file=sys.stderr)
        return EXIT_INVALID_INPUT

    frames: list[NDArray[np.uint8]] = []
    render_mode: RenderMode | None = "rgb_array" if args.gif is not None else None
    started = time.perf_counter()
    try:
        with HighwayEnvBackend(render_mode=render_mode) as backend:

            def capture(world: WorldState) -> None:
                if world.step_index % args.gif_every == 0 or world.collision:
                    frames.append(backend.render())

            outcome = run_scenario(
                scenario,
                backend,
                controller,
                IdealLeadObservationProcessor(),
                run_id=f"sim-{scenario.scenario_hash()[:12]}",
                on_state=capture if args.gif is not None else None,
            )
            print(_summary(scenario, backend, outcome))
    except SimulationError as exc:
        cause = f" ({exc.__cause__!r})" if exc.__cause__ else ""
        print(f"error: simulation failed: {exc}{cause}", file=sys.stderr)
        return EXIT_SIMULATION_FAILED
    print(f"wall time     : {time.perf_counter() - started:.2f} s")

    if args.gif is not None:
        _write_gif(frames, args.gif, scenario.simulation.control_period_s * args.gif_every)
        print(f"gif           : {args.gif} ({len(frames)} frames)")
    return EXIT_OK


def main(argv: Sequence[str] | None = None) -> int:
    """Run the command line and return the exit code."""
    args = _build_parser().parse_args(argv)
    if args.command == "simulate":
        return _simulate(args)
    return EXIT_INVALID_INPUT  # pragma: no cover - argparse rejects unknown commands


if __name__ == "__main__":
    raise SystemExit(main())
