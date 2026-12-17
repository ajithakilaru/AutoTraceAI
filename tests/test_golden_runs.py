"""Golden runs: results must be bit-identical to the stored reference on every platform.

CI runs this file on Linux and Windows against the same reference, so passing on both
means the two platforms produce identical trajectories. A failure after a dependency
upgrade means simulated behaviour changed; see ``tests/golden_runs.py``.
"""

import pytest

from autotrace_ai.simulation.runner import RunOutcome
from tests.golden_runs import CASES, GoldenCase, environment, load_golden, record, run_case

GOLDEN = load_golden()
STORED = {run["case"]: run for run in GOLDEN["runs"]}

REGENERATE = "if the change is intended, regenerate: uv run python -m tests.golden_runs"


def _first_difference(outcome: RunOutcome, stored: list[str]) -> str:
    current = [digest[:16] for digest in outcome.step_digests()]
    for index, (now, then) in enumerate(zip(current, stored, strict=False)):
        if now != then:
            state = outcome.trace.samples[index]
            return f"first differing state: step {index} (t = {state.time_s:g} s)"
    return f"states agree up to step {min(len(current), len(stored)) - 1}; lengths differ"


def test_every_case_has_a_golden_record() -> None:
    assert sorted(STORED) == sorted(case.case_id for case in CASES)


@pytest.mark.parametrize("case", CASES, ids=lambda case: case.case_id)
def test_run_matches_golden_record(case: GoldenCase) -> None:
    outcome = run_case(case)
    current = record(case, outcome)
    stored = STORED[case.case_id]
    context = (
        f"\n  stored with : {GOLDEN['generated_with']}"
        f"\n  running with: {environment()}"
        f"\n  {REGENERATE}"
    )

    assert current["scenario_hash"] == stored["scenario_hash"], (
        "the scenario file changed" + context
    )
    if current["trace_digest"] != stored["trace_digest"]:
        pytest.fail(
            f"{case.case_id}: trace differs from the golden record; "
            f"{_first_difference(outcome, stored['step_digests'])}; "
            f"final ego position {current['final_ego_position_m']!r} m, "
            f"stored {stored['final_ego_position_m']!r} m" + context
        )
    assert current == stored
