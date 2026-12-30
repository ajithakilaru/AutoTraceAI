"""Scenario minimization of real failures with background traffic, from actual HighwayEnv runs.

Run from the repository root (under a minute):

    uv run python examples/minimization_demo.py            # print Markdown
    uv run python examples/minimization_demo.py out.md     # also write it to a file

``docs/minimization_demo.md`` was produced by this script, and a test compares the two.
"""

import sys
import tempfile
from collections.abc import Sequence
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path

from autotrace_ai.faults.counterfactual import observe_original
from autotrace_ai.faults.minimization import export_scenario, run_minimization
from autotrace_ai.ground_truth import FaultConfig, FaultType
from autotrace_ai.ground_truth.investigation import HiddenSetup
from autotrace_ai.minimization.predicate import differences
from autotrace_ai.minimization.report import render_report
from autotrace_ai.schemas import MinimizationConfig, MinimizationResult, load_scenario
from autotrace_ai.simulation.highway_env_backend import HighwayEnvBackend

ROOT = Path(__file__).resolve().parents[1]
CREATED = datetime(2026, 1, 1, tzinfo=UTC)

CASES = (
    (
        "Irrelevant traffic, distance observation bias of +8 m",
        "stop_and_go_traffic",
        FaultConfig(fault_type=FaultType.DISTANCE_OBSERVATION_BIAS, bias_m=8.0),
        MinimizationConfig(),
    ),
    (
        "One background vehicle matters, no fault, numbers rounded",
        "cut_in_dense_traffic",
        FaultConfig(fault_type=FaultType.NOMINAL),
        MinimizationConfig(simplify_numbers=True),
    ),
    (
        "The same with a budget of 5 simulations",
        "cut_in_dense_traffic",
        FaultConfig(fault_type=FaultType.NOMINAL),
        MinimizationConfig(max_simulations=5),
    ),
)
"""Title, scenario file, hidden fault and settings of every case."""


@dataclass(frozen=True)
class DemoCase:
    """One minimized failure and the check of its exported scenario."""

    title: str
    result: MinimizationResult
    differences_after_export: tuple[str, ...]


def run_cases() -> list[DemoCase]:
    """Minimize every case, then run the exported file again with the original defect."""
    cases = []
    with HighwayEnvBackend() as backend, tempfile.TemporaryDirectory() as folder:
        for title, name, fault, config in CASES:
            scenario = load_scenario(ROOT / "configs" / "scenarios" / f"{name}.json")
            outcome, _, _ = run_minimization(
                HiddenSetup(scenario=scenario, faults=(fault,)),
                backend,
                config,
                created_at_utc=CREATED,
            )
            path = Path(folder) / "minimized.json"
            export_scenario(outcome.result.minimized_scenario, path)
            again, _ = observe_original(
                HiddenSetup(scenario=load_scenario(path), faults=(fault,)), backend
            )
            cases.append(
                DemoCase(title, outcome.result, differences(outcome.result.criterion, again))
            )
    return cases


def report(cases: Sequence[DemoCase]) -> str:
    """Return the Markdown report."""
    lines = [
        "# Scenario minimization: demonstration",
        "",
        "Produced by `uv run python examples/minimization_demo.py`. Every number comes from a "
        "simulation made by that script. Faults are synthetic research constructs, and the "
        "controller is simulation-only. The rules are in [minimization.md](minimization.md).",
        "",
        "| Case | Complexity | Traffic actors | Simulations | Status | "
        "Exported file fails the same way |",
        "|---|---:|---:|---:|---|---|",
    ]
    for case in cases:
        result = case.result
        lines.append(
            f"| {case.title} | {result.original_complexity.total} to "
            f"{result.minimized_complexity.total} | {len(result.original_scenario.actors)} to "
            f"{len(result.minimized_scenario.actors)} | {result.simulations_used} | "
            f"{result.status.value} | {'no' if case.differences_after_export else 'yes'} |"
        )
    lines += [
        "",
        "In the second case the slow background vehicle holds the ego back, so that the other "
        "vehicle cuts in close ahead. Without it the run passes, and the search keeps it. "
        "Rounding the position of the vehicle that cuts in was refused, because the headway "
        "violation would have become a different failure, once even a collision.",
    ]
    for case in cases:
        text = render_report(case.result).rstrip("\n")
        lines += [
            "",
            f"## {case.title}",
            "",
            text.replace("\n## ", "\n#### ").replace("# ", "### ", 1),
        ]
    return "\n".join(lines) + "\n"


def main(argv: Sequence[str] | None = None) -> None:
    """Print the report and, if a path is given, write it there."""
    args = sys.argv[1:] if argv is None else list(argv)
    text = report(run_cases())
    print(text)
    if args:
        Path(args[0]).write_text(text, encoding="utf-8", newline="\n")


if __name__ == "__main__":
    main()
