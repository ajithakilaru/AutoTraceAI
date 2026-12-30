"""Markdown report of a scenario minimization."""

from collections import Counter
from typing import Final

from autotrace_ai.schemas.minimization import (
    AttemptOutcome,
    MinimizationAttempt,
    MinimizationResult,
    MinimizationStatus,
)

STATUS_TEXT: Final = {
    MinimizationStatus.ONE_MINIMAL: "1-minimal under the implemented reduction rules: each "
    "remaining element was removed on its own, and every time the scenario became invalid or "
    "the failure changed. A smaller scenario may still exist.",
    MinimizationStatus.LOCALLY_MINIMIZED: "Locally minimized, not shown to be 1-minimal: the "
    "search finished, but some single removal could not be judged.",
    MinimizationStatus.INCOMPLETE_BUDGET: "Incomplete: the simulation budget ran out. The "
    "scenario preserves the failure, but it may shrink further.",
    MinimizationStatus.NOT_REPRODUCED: "Nothing was simplified, because the original failure "
    "did not repeat bit for bit.",
}


def failure_preserved(result: MinimizationResult) -> bool:
    """Return whether the minimized scenario was run and showed the required failure."""
    return result.reproduced  # a candidate is current only after the predicate accepted it


def size_rows(result: MinimizationResult) -> list[tuple[str, str, str]]:
    """Return label, before and after of every size figure."""
    before, after = result.original_complexity, result.minimized_complexity
    old, new = result.original_scenario, result.minimized_scenario
    return [
        ("Optional actors", str(before.optional_actors), str(after.optional_actors)),
        ("Events", str(before.events), str(after.events)),
        (
            "Configuration elements",
            str(before.configuration_elements),
            str(after.configuration_elements),
        ),
        ("Complexity (sum)", str(before.total), str(after.total)),
        ("All traffic actors", str(len(old.actors)), str(len(new.actors))),
        ("Lanes", str(old.lane_count), str(new.lane_count)),
        ("Duration", f"{old.simulation.duration_s:g} s", f"{new.simulation.duration_s:g} s"),
    ]


def reduction_percent(result: MinimizationResult) -> float:
    """Return by how much the complexity sum fell, in percent."""
    before = result.original_complexity.total
    return 100.0 * (before - result.minimized_complexity.total) / before


def experiment_text(result: MinimizationResult) -> str:
    """Return how many candidates and simulations the search needed."""
    counts = Counter(a.outcome for a in result.attempts)
    reused = sum(a.reused_run for a in result.attempts)
    return (
        f"{result.simulations_used} of at most {result.config.max_simulations} simulations "
        f"(the reproduction included) for {len(result.attempts)} candidates: "
        f"{counts[AttemptOutcome.ACCEPTED]} accepted, "
        f"{counts[AttemptOutcome.REJECTED_FAILURE_CHANGED]} rejected because the failure "
        f"changed, {counts[AttemptOutcome.REJECTED_INVALID]} invalid and never executed, "
        f"{counts[AttemptOutcome.UNRESOLVED]} unresolved; {reused} answered by an earlier run"
    )


def _attempt_row(attempt: MinimizationAttempt) -> str:
    what = ", ".join(f"`{e}`" for e in attempt.elements)
    if attempt.description:
        what += f" ({attempt.description})"
    if attempt.dependent_elements:
        what += "; with it " + ", ".join(f"`{e}`" for e in attempt.dependent_elements)
    run = "-" if attempt.run_id is None else f"`{attempt.run_id.rsplit('-', 1)[-1]}`"
    if attempt.reused_run:
        run += " (re-used)"
    reasons = "; ".join(attempt.reasons).replace("|", "/").replace("\n", " ") or "-"
    return (
        f"| {attempt.attempt_id.rsplit('-', 1)[-1]} | {attempt.phase.value.replace('_', ' ')} | "
        f"{what} | {attempt.outcome.value.replace('_', ' ')} | {run} | {reasons} |"
    )


def render_report(result: MinimizationResult) -> str:
    """Render the report as Markdown."""
    criterion = result.criterion
    trigger = criterion.trigger
    lines = [
        f"# Scenario minimization {result.minimization_id}",
        "",
        f"**{STATUS_TEXT[result.status]}**",
        "",
        f"- Original run: `{result.original.run_id}`, scenario "
        f"`{result.original_scenario.name}`, hash `{result.original.scenario_hash}`, seed "
        f"{result.original.seed}",
        f"- Reproduced bit for bit: {'yes' if result.reproduced else '**no**'}",
        f"- Minimized run: `{result.minimized_run.run_id}`, scenario hash "
        f"`{result.minimized_run.scenario_hash}`",
        f"- Failure preserved: {'yes' if failure_preserved(result) else '**not tested**'}",
        f"- Complexity reduced by {reduction_percent(result):.0f} %",
        f"- Experiments: {experiment_text(result)}",
        "",
        "| Size | Before | After |",
        "|---|---:|---:|",
        *(f"| {' | '.join(row)} |" for row in size_rows(result)),
        "",
        "## What had to be preserved",
        "",
        f"- Failure mode: {criterion.failure_mode.value}",
        f"- Violated requirements, exactly: {', '.join(criterion.violated_requirement_ids)}",
        f"- Affected actor: {criterion.affected_actor_id or 'none'}",
        "- Triggering event: "
        + (
            "none"
            if trigger is None
            else f"{trigger.event_type} of `{trigger.actor_id}` at {trigger.time_s:.2f} s"
        ),
        f"- Delay from there to the violation: {criterion.delay_s:.2f} s; both times within "
        f"{criterion.timing_tolerance_s:g} s",
        f"- Events in between, in order: {', '.join(criterion.event_sequence)}",
        "",
        "## Elements",
        "",
        f"- Protected: {', '.join(f'`{e}`' for e in result.protected_elements)}",
        "- Unprotected but still present: "
        + (", ".join(f"`{e}`" for e in result.remaining_elements) or "none"),
        "",
        "## Attempts",
        "",
        "| Attempt | Phase | Elements | Outcome | Run | Why not |",
        "|---|---|---|---|---|---|",
        *(_attempt_row(a) for a in result.attempts),
        "",
        "## Limits",
        "",
        "- No global minimum is claimed. The search does not try every subset.",
        "- The result reproduces this failure of this simulation-only controller with the "
        "defect of the original run, whatever that is.",
        "- The complexity counts elements without weights and says nothing about how hard the "
        "scenario is to drive.",
    ]
    if result.numbers_complete is not None:
        lines.append(
            "- Numbers were rounded within fixed bounds, one after the other. "
            + (
                "They are not claimed to be the simplest possible."
                if result.numbers_complete
                else "The budget ended this before every number was tried."
            )
        )
    return "\n".join([*lines, ""])
