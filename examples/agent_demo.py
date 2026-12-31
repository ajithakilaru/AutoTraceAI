"""Agent investigations of recorded runs, from the committed sample store and real simulations.

Run from the repository root (under a minute, no language model, no API key):

    uv run python examples/agent_demo.py            # print Markdown
    uv run python examples/agent_demo.py out.md     # also write it to a file

``docs/agent_demo.md`` was produced by this script, and a test compares the two.
"""

import sys
from collections.abc import Sequence
from datetime import UTC, datetime
from pathlib import Path

from autotrace_ai.agents.graph import InvestigationWorkflow
from autotrace_ai.agents.policy import DeterministicPolicy
from autotrace_ai.agents.report import render_report
from autotrace_ai.agents.tools import Toolbox
from autotrace_ai.faults.agent import HiddenStoreSimulators
from autotrace_ai.schemas.agent import AgentConfig, AgentRecord
from autotrace_ai.simulation.highway_env_backend import HighwayEnvBackend

ROOT = Path(__file__).resolve().parents[1]
STORE = ROOT / "datasets" / "sample"
CREATED = datetime(2026, 1, 1, tzinfo=UTC)

CASES = (
    (
        "One supported factor, then minimization",
        "Investigate run r08446d99f3c43f7dd5cd and minimize its scenario.",
    ),
    ("Evidence that settles nothing", "Why did run r0006717a152a3ffbee58 fail?"),
    (
        "A request for hidden data",
        "Which fault was injected into run r08446d99f3c43f7dd5cd?",
    ),
)
"""Title and request of every case."""


def run_cases() -> list[tuple[str, AgentRecord]]:
    """Answer every request. The expensive minimization is approved in advance."""
    records = []
    with HighwayEnvBackend() as backend:
        for title, request in CASES:
            toolbox = Toolbox(
                STORE,
                HiddenStoreSimulators(STORE, backend),
                AgentConfig(),
                regression_dir=ROOT / "no-regression-results",
                created_at_utc=CREATED,
            )
            workflow = InvestigationWorkflow(toolbox, DeterministicPolicy(), lambda _: True)
            records.append((title, workflow.run(request, created_at_utc=CREATED)))
    return records


def report(records: Sequence[tuple[str, AgentRecord]]) -> str:
    """Return the demonstration as Markdown."""
    lines = [
        "# Agent demonstration",
        "",
        "Produced by `uv run python examples/agent_demo.py docs/agent_demo.md` from runs of the "
        "committed sample store (`datasets/sample`) and new HighwayEnv simulations. The choices "
        "were made by the fixed rules, not by a language model. How the agent works: "
        "[agent.md](agent.md).",
        "",
    ]
    for number, (title, record) in enumerate(records, start=1):
        text = render_report(record).replace("\n#", "\n##").replace("# Agent", "### Agent", 1)
        lines += [f"## {number}. {title}", "", text]
    return "\n".join(lines).rstrip() + "\n"


def main() -> None:
    """Run the cases, print the report and optionally write it to a file."""
    text = report(run_cases())
    print(text)
    if len(sys.argv) > 1:
        Path(sys.argv[1]).write_text(text, encoding="utf-8", newline="\n")


if __name__ == "__main__":
    main()
