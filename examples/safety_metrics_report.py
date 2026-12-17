"""Engineering safety-metrics report from actual HighwayEnv runs.

Run from the repository root (a few seconds):

    uv run python examples/safety_metrics_report.py            # print Markdown
    uv run python examples/safety_metrics_report.py out.md     # also write it to a file

It runs every sample scenario nominally and a selection of scenario and synthetic-fault
combinations, records each run's telemetry, and judges it with the deterministic safety
oracle (settings eval_v1). It prints:

1. the metrics of every run, with its verdict under the scenario's own requirements;
2. the verdict under the extended requirement set ``configs/safety/requirements_extended.json``,
   with the first violation, the failure mode and the affected actor.

Every number comes from a run made by this script; nothing is typed in. The tables in
``docs/safety_metrics.md`` were produced by it. Fault runs are research constructs, and
an active fault is not a failure: the verdict comes from the requirements alone.
"""

import sys
from collections.abc import Sequence
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path

from autotrace_ai import __version__
from autotrace_ai.faults.experiment import run_experiment
from autotrace_ai.ground_truth import ExperimentSpec, FaultConfig, SafetyEvaluation
from autotrace_ai.hashing import model_hash
from autotrace_ai.safety.evaluator import evaluate_run
from autotrace_ai.safety.report import markdown_table
from autotrace_ai.safety.signature import failure_signature
from autotrace_ai.schemas import (
    FailureSignature,
    RequirementSet,
    SafetyEvaluationConfig,
    load_json,
    load_scenario,
)
from autotrace_ai.simulation.highway_env_backend import HighwayEnvBackend
from autotrace_ai.telemetry.metadata import experiment_metadata, simulation_result

ROOT = Path(__file__).resolve().parents[1]
CASES: tuple[tuple[str, str], ...] = (
    ("emergency_braking", "nominal"),
    ("cut_in", "nominal"),
    ("stop_and_go", "nominal"),
    ("emergency_braking_traffic", "nominal"),
    ("cut_in_traffic", "nominal"),
    ("cut_in_close", "nominal"),
    ("emergency_braking", "braking_response_delay"),
    ("emergency_braking", "braking_response_delay_severe"),
    ("emergency_braking", "braking_response_delay_late_onset"),
    ("emergency_braking", "distance_observation_bias"),
    ("emergency_braking", "relative_velocity_observation_delay"),
    ("emergency_braking", "relative_velocity_observation_delay_severe"),
    ("cut_in", "braking_response_delay"),
    ("stop_and_go", "distance_observation_bias"),
    ("stop_and_go", "distance_observation_bias_mild"),
    ("stop_and_go", "distance_observation_bias_conservative"),
)
"""(scenario file, fault file) pairs, by name in ``configs/``."""


@dataclass(frozen=True)
class CaseResult:
    """The evaluations of one case."""

    label: str
    scenario_hash: str
    own: SafetyEvaluation
    own_signature: FailureSignature | None
    extended: SafetyEvaluation
    extended_signature: FailureSignature | None


def run_cases(
    cases: Sequence[tuple[str, str]] = CASES,
    config: SafetyEvaluationConfig | None = None,
) -> list[CaseResult]:
    """Run and judge every case."""
    settings = config or SafetyEvaluationConfig()
    extended = load_json(ROOT / "configs" / "safety" / "requirements_extended.json", RequirementSet)
    results: list[CaseResult] = []
    with HighwayEnvBackend() as backend:
        for number, (scenario_name, fault_name) in enumerate(cases):
            scenario = load_scenario(ROOT / "configs" / "scenarios" / f"{scenario_name}.json")
            fault = load_json(ROOT / "configs" / "faults" / f"{fault_name}.json", FaultConfig)
            run_id = f"report-{number:03d}"
            run = run_experiment(
                ExperimentSpec(scenario=scenario, fault=fault), backend, run_id=run_id
            )
            metadata = experiment_metadata(
                scenario,
                run_id=run_id,
                backend_name=backend.name,
                backend_version=backend.version,
                created_at_utc=datetime(2026, 1, 1, tzinfo=UTC),
            )
            result = simulation_result(run.outcome, metadata)
            outcome = run.outcome
            table, own = evaluate_run(
                scenario, result, outcome.trace, outcome.signals, config=settings
            )
            _, wide = evaluate_run(
                scenario,
                result,
                outcome.trace,
                outcome.signals,
                requirements=extended.requirements,
                config=settings,
            )
            if table is None:
                raise RuntimeError(f"run {run_id} is inconsistent: {own.invalid_reasons}")
            label = scenario_name if fault_name == "nominal" else f"{scenario_name} + {fault_name}"
            results.append(
                CaseResult(
                    label=label,
                    scenario_hash=scenario.scenario_hash(),
                    own=own,
                    own_signature=failure_signature(own, table, result),
                    extended=wide,
                    extended_signature=failure_signature(wide, table, result),
                )
            )
    return results


def _violation_cell(evaluation: SafetyEvaluation, signature: FailureSignature | None) -> str:
    if signature is None:
        return "-"
    actor = signature.affected_actor_id or "-"
    return (
        f"{evaluation.first_violation_time_s:.2f} s | {signature.failure_mode.value} | {actor} "
        f"| {', '.join(signature.violated_requirement_ids)}"
    )


def report(results: Sequence[CaseResult], config: SafetyEvaluationConfig | None = None) -> str:
    """Return the Markdown report of ``results``."""
    settings = config or SafetyEvaluationConfig()
    lines = [
        f"Produced by `uv run python examples/safety_metrics_report.py` with autotrace-ai "
        f"{__version__}, oracle settings `{settings.name}` (hash "
        f"`{model_hash(settings)[:16]}`), seed 42 in every scenario.",
        "",
        "Metrics and verdict under each scenario's own requirements:",
        "",
        markdown_table([(result.label, result.own) for result in results]),
        "",
        "Verdict under the extended requirement set `extended_v1`:",
        "",
        "| run | verdict | first violation | failure mode | affected actor | violated |",
        "|---|---|---|---|---|---|",
    ]
    for result in results:
        cell = _violation_cell(result.extended, result.extended_signature)
        if cell == "-":
            cell = "- | - | - | -"
        lines.append(f"| {result.label} | {result.extended.verdict.value.upper()} | {cell} |")
    lines += ["", "Scenario hashes:", ""]
    seen: set[str] = set()
    for result in results:
        name = result.label.split(" + ")[0]
        if name not in seen:
            seen.add(name)
            lines.append(f"- `{name}`: `{result.scenario_hash}`")
    return "\n".join(lines) + "\n"


def main(argv: Sequence[str] | None = None) -> None:
    """Print the report and, if a path is given, write it there."""
    args = sys.argv[1:] if argv is None else list(argv)
    text = report(run_cases())
    print(text)
    if args:
        Path(args[0]).write_text(text, encoding="utf-8")


if __name__ == "__main__":
    main()
