"""The complete engineering workflow in a few minutes, on the committed sample data.

Every step is a normal command of ``autotrace-ai``, checked for its exit code and for the
result it must report. Nothing is precomputed except the sample runs and the diagnosis model,
and nothing outside the output folder is written. No network access and no key is used.
"""

import contextlib
import io
import shutil
import time
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Final

from autotrace_ai.diagnosis.ranking import model_path

SAMPLE: Final = Path("datasets/sample")
MODEL: Final = Path("configs/models/diagnosis_large_v1.json")
RUN: Final = "r08446d99f3c43f7dd5cd"
"""Sample run that collides in stop-and-go traffic."""
SCENARIO: Final = "configs/scenarios/stop_and_go_traffic.json"
DEFECTIVE: Final = "configs/systems/acc_v1_1_centre_gap.json"
_MARKER: Final = ".autotrace_quick_demo"


@dataclass(frozen=True)
class Step:
    """One command and what its output must contain."""

    title: str
    command: tuple[str, ...]
    expected: str


def _steps(output: Path) -> list[Step]:
    store = str(output / "store")
    minimized = output / "minimizations"
    return [
        Step(
            "Simulate a scenario with a synthetic sensor fault and judge it",
            (
                *("evaluate", SCENARIO, "--fault", "configs/faults/distance_observation_bias.json"),
                *("--plot", str(output / "failure.png")),
            ),
            "FAIL",
        ),
        Step(
            "Check the recorded sample runs",
            ("dataset-summary", "--store", store, "--validate", "--deep"),
            "sample_v1",
        ),
        Step(
            "Rank hypotheses for a failed run with the trained model",
            (
                *("diagnose", "--store", store, "--dataset", "sample_v1", "--run", RUN),
                *("--method", "supervised"),
            ),
            "1. distance_sensing",
        ),
        Step(
            "Test the hypotheses by counterfactual simulation",
            (
                *("investigate", "--store", store, "--run", RUN),
                *("--output", str(output / "investigations")),
            ),
            "One component is a supported contributing factor",
        ),
        Step(
            "Minimize a failure of a defective software version",
            ("minimize", SCENARIO, "--system", DEFECTIVE, "--output", str(minimized)),
            "failure kept  : yes",
        ),
        Step(
            "Turn the minimized failure into a regression case",
            (
                *("regression", "export", "--name", "quick_demo_case", "--minimization"),
                *("{minimization}", "--output", str(output / "cases")),
            ),
            "case written",
        ),
        Step(
            "Check that the corrected version fixes it",
            (
                *("regression", "run", "--cases", str(output / "cases")),
                *("--output", str(output / "regression")),
            ),
            "fixed failure (satisfied: yes)",
        ),
        Step(
            "Ask the agent, with fixed rules and without a language model",
            (
                *("agent", "ask", f"Investigate run {RUN}", "--mode", "deterministic"),
                *("--store", store, "--output", str(output / "agent"), "--approve", "never"),
                *("--regression-dir", str(output / "regression")),
            ),
            "supported contributing factor",
        ),
    ]


def _prepare(output: Path) -> None:
    if output.exists() and any(output.iterdir()):
        if not (output / _MARKER).is_file():
            raise ValueError(f"{output} is not empty and was not made by the quick demo")
        shutil.rmtree(output)
    if not SAMPLE.is_dir() or not MODEL.is_file():
        raise ValueError("run the quick demo in the project folder")
    output.mkdir(parents=True, exist_ok=True)
    (output / _MARKER).touch()
    shutil.copytree(SAMPLE, output / "store")
    model = model_path(output / "store", "sample_v1")
    model.parent.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(MODEL, model)


def run_quick_demo(output: Path, run: Callable[[list[str]], int]) -> bool:
    """Run every step, print what it reports and write a summary.

    Args:
        output: Folder for all results. A folder of an earlier demo is replaced.
        run: Runs a command line and returns its exit code.

    Returns:
        Whether every step gave the expected result. The first failure stops the demo.

    Raises:
        ValueError: If the folder holds something else, or the project files are missing.
    """
    _prepare(output)
    steps = _steps(output)
    lines = ["# Quick demo", "", "| Step | Command | Result | Time |", "|---|---|---|---:|"]
    passed = True
    for number, step in enumerate(steps, start=1):
        command = list(step.command)
        if "{minimization}" in command:
            (folder,) = (output / "minimizations").iterdir()
            command[command.index("{minimization}")] = str(folder)
        shown = "autotrace-ai " + " ".join(f'"{c}"' if " " in c else c for c in command)
        print(f"\n=== {number}/{len(steps)} {step.title}\n$ {shown}\n", flush=True)
        captured = io.StringIO()
        started = time.perf_counter()
        with contextlib.redirect_stdout(captured):
            code = run(command)
        seconds = time.perf_counter() - started
        text = captured.getvalue()
        print(text, flush=True)
        (output / f"step_{number}.txt").write_text(text, encoding="utf-8", newline="\n")
        passed = code == 0 and step.expected.lower() in text.lower()
        result = "as expected" if passed else f"NOT as expected (exit code {code})"
        lines.append(f"| {number}. {step.title} | `{shown}` | {result} | {seconds:.1f} s |")
        if not passed:
            print(f"error: step {number} must exit with 0 and report {step.expected!r}")
            break
    summary = output / "summary.md"
    summary.write_text("\n".join([*lines, ""]), encoding="utf-8", newline="\n")
    done = len(lines) - 4 if passed else len(lines) - 5
    print(f"\nquick demo    : {done} of {len(steps)} steps as expected\nsummary       : {summary}")
    return passed
