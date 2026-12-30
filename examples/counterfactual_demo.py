"""Counterfactual investigations of controlled failures, from actual HighwayEnv runs.

Run from the repository root (under a minute):

    uv run python examples/counterfactual_demo.py            # print Markdown
    uv run python examples/counterfactual_demo.py out.md     # also write it to a file

It injects one synthetic fault of each kind into a scenario that passes without it, two
faults at once, and none at all into a scenario that is too hard, and investigates every
failure. The investigation does not know what was injected; the column *Injected on* is
added afterwards. ``docs/counterfactual_demo.md`` was produced by this script, and a test
compares the two.
"""

import sys
from collections.abc import Sequence
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path

from autotrace_ai.counterfactual.report import conclusion_text, finding_rows
from autotrace_ai.faults.counterfactual import (
    observe_original,
    run_investigation,
    safety_comparison,
)
from autotrace_ai.faults.injector import FAULT_COMPONENT
from autotrace_ai.ground_truth import FaultConfig, FaultType
from autotrace_ai.ground_truth.investigation import HiddenSetup, InvestigationGroundTruth
from autotrace_ai.hashing import model_hash
from autotrace_ai.schemas import (
    FindingStatus,
    InvestigationConfig,
    InvestigationResult,
    InvestigationStrategy,
    load_scenario,
)
from autotrace_ai.simulation.highway_env_backend import HighwayEnvBackend

ROOT = Path(__file__).resolve().parents[1]
CREATED = datetime(2026, 1, 1, tzinfo=UTC)
RANDOM_SEEDS = range(5)

NOMINAL = FaultConfig(fault_type=FaultType.NOMINAL)


def _brake(delay_s: float) -> FaultConfig:
    return FaultConfig(fault_type=FaultType.BRAKING_RESPONSE_DELAY, delay_s=delay_s)


def _speed(delay_s: float) -> FaultConfig:
    return FaultConfig(fault_type=FaultType.RELATIVE_VELOCITY_OBSERVATION_DELAY, delay_s=delay_s)


_BIAS = FaultConfig(fault_type=FaultType.DISTANCE_OBSERVATION_BIAS, bias_m=8.0)

CASES: tuple[tuple[str, str, tuple[FaultConfig, ...]], ...] = (
    ("Braking response delay, 1.5 s", "emergency_braking", (_brake(1.5),)),
    ("Distance observation bias, +8 m", "stop_and_go", (_BIAS,)),
    ("Relative velocity observation delay, 2 s", "emergency_braking", (_speed(2.0),)),
    ("Two faults, each repair is enough", "emergency_braking", (_brake(0.8), _speed(1.0))),
    ("Two faults, only both repairs help", "emergency_braking", (_brake(1.5), _speed(2.0))),
    ("No fault, demanding scenario", "cut_in_close", (NOMINAL,)),
)
"""Title, scenario file and hidden faults of every case."""


@dataclass(frozen=True)
class DemoCase:
    """One investigated case."""

    title: str
    scenario_name: str
    result: InvestigationResult
    hidden: InvestigationGroundTruth


def run_cases() -> list[DemoCase]:
    """Investigate every case with the rule-guided strategy, pairs enabled."""
    cases = []
    with HighwayEnvBackend() as backend:
        for title, scenario_name, faults in CASES:
            scenario = load_scenario(ROOT / "configs" / "scenarios" / f"{scenario_name}.json")
            outcome, _, hidden = run_investigation(
                HiddenSetup(scenario=scenario, faults=faults),
                backend,
                InvestigationConfig(test_pairs=True),
                created_at_utc=CREATED,
            )
            cases.append(DemoCase(title, scenario_name, outcome.result, hidden))
    return cases


def simulations_to_support() -> list[tuple[str, int, float]]:
    """Return, per single-fault case, the simulations until the first supported factor.

    The random strategy is averaged over ``RANDOM_SEEDS``. The reproduction counts.
    """
    rows = []
    with HighwayEnvBackend() as backend:
        for title, scenario_name, faults in CASES[:3]:
            scenario = load_scenario(ROOT / "configs" / "scenarios" / f"{scenario_name}.json")
            setup = HiddenSetup(scenario=scenario, faults=faults)
            configs = [InvestigationConfig(stop_at_first_support=True)] + [
                InvestigationConfig(
                    strategy=InvestigationStrategy.RANDOM,
                    strategy_seed=seed,
                    stop_at_first_support=True,
                )
                for seed in RANDOM_SEEDS
            ]
            original = observe_original(setup, backend)
            outcomes = [
                run_investigation(setup, backend, c, original=original, created_at_utc=CREATED)[0]
                for c in configs
            ]
            used = [outcome.result.simulations_used for outcome in outcomes]
            rows.append((title, used[0], sum(used[1:]) / len(used[1:])))
    return rows


def _injected(faults: Sequence[FaultConfig]) -> str:
    names = [FAULT_COMPONENT[fault.fault_type] for fault in faults]
    return ", ".join(sorted(n.value for n in names if n is not None)) or "nothing"


def _supported(result: InvestigationResult) -> str:
    wanted = FindingStatus.SUPPORTED_CONTRIBUTING_FACTOR
    rows = zip(finding_rows(result), result.findings, strict=True)
    return "; ".join(row[1] for row, finding in rows if finding.status is wanted) or "none"


def report(cases: Sequence[DemoCase], effort: Sequence[tuple[str, int, float]]) -> str:
    """Return the Markdown report."""
    settings = model_hash(cases[0].result.config)
    lines = [
        "# Counterfactual investigation: demonstration",
        "",
        "Produced by `uv run python examples/counterfactual_demo.py`. Every number comes from "
        "a simulation made by that script. Faults are synthetic research constructs and the "
        "controller is simulation-only.",
        "",
        f"Seed 42 in every scenario; investigation settings hash `{settings[:16]}`.",
        "",
        "## Summary",
        "",
        "The investigation did not know the column *Injected on*. *Supported* means that the "
        "repair removes this failure; it is not proof of a sole root cause.",
        "",
        "| Case | Scenario | Injected on | Supported | Conclusion | Simulations |",
        "|---|---|---|---|---|---:|",
    ]
    lines += [
        f"| {c.title} | {c.scenario_name} | {_injected(c.hidden.setup.faults)} | "
        f"{_supported(c.result)} | {c.result.conclusion.value} | {c.result.simulations_used} |"
        for c in cases
    ]
    lines += [
        "",
        "## Rule-guided against random order",
        "",
        "Simulations until the first supported factor, the reproduction included. The random "
        f"strategy is the mean over {len(RANDOM_SEEDS)} seeds. Three cases are too few to "
        "generalise from.",
        "",
        "| Case | Rule-guided | Random (mean) |",
        "|---|---:|---:|",
        *(f"| {title} | {guided} | {mean:.1f} |" for title, guided, mean in effort),
    ]
    for case in cases:
        result = case.result
        lines += [
            "",
            f"## {case.title}",
            "",
            f"Scenario `{case.scenario_name}`, hash `{result.original.scenario_hash}`; "
            f"investigation `{result.investigation_id}`; reproduced bit for bit: "
            f"{'yes' if result.reproduced else 'no'}.",
            "",
            f"**{conclusion_text(result)}**",
            "",
            "| Hypothesis | About | Status | Why |",
            "|---|---|---|---|",
            *(f"| {' | '.join(row)} |" for row in finding_rows(result)),
        ]
        if result.ambiguities:
            lines += ["", "Left open:", "", *(f"- {note}" for note in result.ambiguities)]
        lines += [
            "",
            "True safety metrics (added after the investigation):",
            "",
            safety_comparison(result, case.hidden),
        ]
    return "\n".join(lines) + "\n"


def main(argv: Sequence[str] | None = None) -> None:
    """Print the report and, if a path is given, write it there."""
    args = sys.argv[1:] if argv is None else list(argv)
    text = report(run_cases(), simulations_to_support())
    print(text)
    if args:
        Path(args[0]).write_text(text, encoding="utf-8", newline="\n")


if __name__ == "__main__":
    main()
