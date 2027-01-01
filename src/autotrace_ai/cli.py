"""Command-line interface: ``autotrace-ai <command>``.

Commands:

* ``simulate``: run one scenario headless in HighwayEnv with the simulation-only
  ACC/AEB controller (or an open-loop test controller) and print a summary.
  Optionally write a telemetry plot and an animated GIF of the run.
* ``compare``: run one scenario twice with the same seed, nominally and with a
  synthetic fault, and print what each run did. Optionally restore components to
  nominal in the fault run and write a comparison plot.
* ``evaluate``: run one scenario, optionally with a synthetic fault, record its
  telemetry and judge it with the deterministic safety oracle: metrics, requirement
  outcomes, the verdict pass, fail or invalid, and the failure signature. Optionally
  write a trace plot.
* ``generate-dataset``: plan and run a synthetic dataset of nominal and faulty paired
  experiments into an experiment store, incrementally: a repeated call resumes where an
  interrupted one stopped and never simulates a stored run again.
* ``dataset-summary``: print the counts, fault and verdict distributions, partitions,
  runtime and storage of a stored dataset, and optionally validate it.
* ``extract-features``: compute, or re-use, the versioned feature tables of a stored
  dataset: restricted (public data only) and optionally simulator-assisted features.
* ``cluster``: cluster failed runs with K-Means or HDBSCAN, evaluate against hidden
  fault labels only in the benchmark evaluator, and write plots and a Markdown report.
* ``autoencoder``: the same for embeddings of an optional PyTorch telemetry autoencoder.
* ``investigate``: test failure hypotheses of a failed run by counterfactual simulation.
* ``minimize``: shrink the scenario of a failed run while the same failure is preserved.
* ``regression``: export regression cases and run them against two software versions.
* ``agent ask``: answer a request about recorded runs with the LangGraph workflow, by fixed
  rules or, with ``--mode llm``, with a language model. ``agent evaluate`` scores it.
* ``dashboard``: open the Streamlit dashboard in the browser.
* ``quick-demo``: the complete workflow on the committed sample data, offline.
* ``release-benchmark``: measure every part on fresh scenarios and write a report.
* ``train-diagnosis``: train the diagnosis model on the labels of development failures.
* ``diagnose``: rank failure hypotheses of failed runs from public data only.
* ``score-diagnosis``: score stored diagnoses against the hidden fault labels.

``compare``, ``evaluate``, ``generate-dataset`` and ``dataset-summary`` are operator
tools of the execution layer: they read fault configurations and print true values or
fault distributions. Their output is ground truth and must not be fed to a blind
diagnosis.

Exit codes: 0 when the simulation ran and was judged (a collision or a fail verdict is
a valid outcome), 1 when the simulator failed (the run is then invalid) or, for the
dataset commands, when a run's simulation failed or validation found a problem, 2 for
invalid input, including an infeasible scenario, a conflicting dataset recipe or a plan
larger than allowed.
"""

import argparse
import json
import os
import subprocess
import sys
import tempfile
import time
from collections.abc import Callable, Sequence
from dataclasses import replace
from datetime import UTC, datetime
from pathlib import Path

import numpy as np
import pandas as pd
from numpy.typing import NDArray
from pydantic import ValidationError

from autotrace_ai.agents.evaluation import load_questions, render_evaluation
from autotrace_ai.agents.graph import InvestigationWorkflow
from autotrace_ai.agents.llm_policy import LlmPolicy
from autotrace_ai.agents.policy import AgentPolicy, DeterministicPolicy
from autotrace_ai.agents.provider import OpenRouterModel
from autotrace_ai.agents.report import render_report as render_agent_report
from autotrace_ai.agents.settings import agent_config, llm_settings
from autotrace_ai.agents.tools import Toolbox
from autotrace_ai.benchmarks.clustering import (
    ClusteringBenchmark,
    benchmark_clustering,
    render_report,
    write_benchmark,
    write_cluster_profiles,
    write_pca_scatter,
    write_representative_telemetry,
)
from autotrace_ai.benchmarks.diagnosis import (
    SCENARIO_BASELINE,
    rankings_of,
    render_diagnosis_report,
    scenario_type_rankings,
    score_method,
    write_scores,
)
from autotrace_ai.benchmarks.strategies import develop, mean_tests, run_benchmark
from autotrace_ai.benchmarks.strategies import render_report as render_strategy_report
from autotrace_ai.benchmarks.strategy_cases import development_cases, fresh_cases
from autotrace_ai.control.controller import AccAebController
from autotrace_ai.counterfactual.engine import (
    InterventionIsolationError,
    NotAFailureError,
    investigation_id,
    summarise,
)
from autotrace_ai.counterfactual.report import conclusion_text, finding_rows
from autotrace_ai.datasets.runner import (
    DEFAULT_MAX_PLANNED_RUNS,
    DatasetConflictError,
    PlanTooLargeError,
    generate_dataset,
)
from autotrace_ai.datasets.summary import format_summary, summarize
from autotrace_ai.datasets.validation import validate_dataset
from autotrace_ai.diagnosis.ranking import (
    diagnose_label_free,
    diagnose_supervised,
    diagnoses_path,
    model_path,
    write_json,
)
from autotrace_ai.faults.agent import RECORD_FILE as AGENT_RECORD_FILE
from autotrace_ai.faults.agent import (
    HiddenStoreSimulators,
    evaluate_question,
    save_agent_investigation,
)
from autotrace_ai.faults.counterfactual import (
    OPERATOR_REPORT_FILE,
    REPORT_FILE,
    RESULT_FILE,
    load_investigation,
    observe_original,
    run_investigation,
    safety_comparison,
    save_investigation,
    stored_run,
)
from autotrace_ai.faults.experiment import (
    ObservedBehaviour,
    PairComparison,
    compare,
    run_experiment,
    run_pair,
)
from autotrace_ai.faults.minimization import (
    REPORT_FILE as MINIMIZATION_REPORT_FILE,
)
from autotrace_ai.faults.minimization import (
    RESULT_FILE as MINIMIZATION_FILE,
)
from autotrace_ai.faults.minimization import (
    SCENARIO_FILE,
    export_scenario,
    load_minimization,
    run_minimization,
    save_minimization,
)
from autotrace_ai.faults.regression import RESULT_FILE as REGRESSION_FILE
from autotrace_ai.faults.regression import (
    BackendSystemRunner,
    export_minimization,
    save_suite,
)
from autotrace_ai.ground_truth.dataset import DatasetConfig, PlanStatus
from autotrace_ai.ground_truth.evaluation import SafetyEvaluation
from autotrace_ai.ground_truth.faults import ExperimentSpec, FaultConfig, FaultType
from autotrace_ai.ground_truth.investigation import HiddenSetup
from autotrace_ai.ground_truth.reference import WorldState
from autotrace_ai.hashing import model_hash, sha256_hex
from autotrace_ai.interfaces.blind import DrivingController
from autotrace_ai.minimization.engine import minimization_id
from autotrace_ai.minimization.report import (
    STATUS_TEXT,
    experiment_text,
    failure_preserved,
    reduction_percent,
    size_rows,
)
from autotrace_ai.ml.assisted import assisted_feature_table
from autotrace_ai.ml.clustering import (
    ClusteringError,
    cluster_dataset,
    write_clustering_result,
)
from autotrace_ai.ml.features import FeatureSet
from autotrace_ai.ml.pipeline import FeatureTableManifest, restricted_feature_table, table_path
from autotrace_ai.regression.cases import load_cases, nominal_case, save_case
from autotrace_ai.regression.report import SCOPE_NOTE, comparison_rows, summary_lines
from autotrace_ai.regression.runner import run_suite
from autotrace_ai.safety.evaluator import evaluate_run
from autotrace_ai.safety.report import format_requirement, metric_lines
from autotrace_ai.safety.signature import failure_signature
from autotrace_ai.scenarios.feasibility import ScenarioFeasibilityError
from autotrace_ai.schemas.agent import ApprovalRequest, PolicyKind
from autotrace_ai.schemas.clustering import ClusteringFeatureSet, ClusteringMethod
from autotrace_ai.schemas.dataset import PartitionName
from autotrace_ai.schemas.diagnosis import DiagnosisMethod, DiagnosisModel, DiagnosisSet
from autotrace_ai.schemas.failure import FailureSignature
from autotrace_ai.schemas.intervention import (
    Component,
    EnvironmentChange,
    EnvironmentChangeKind,
    Intervention,
)
from autotrace_ai.schemas.investigation import (
    InvestigationConfig,
    InvestigationStrategy,
    ObservedRun,
    RunSummary,
)
from autotrace_ai.schemas.io import load_json, load_scenario
from autotrace_ai.schemas.minimization import MinimizationConfig
from autotrace_ai.schemas.regression import RegressionOutcome
from autotrace_ai.schemas.safety import RequirementSet, SafetyEvaluationConfig, Verdict
from autotrace_ai.schemas.scenario import ControllerParameters, ScenarioConfig
from autotrace_ai.schemas.system import SystemVersion
from autotrace_ai.simulation.controllers import ConstantAccelerationController
from autotrace_ai.simulation.errors import SimulationError
from autotrace_ai.simulation.highway_env_backend import HighwayEnvBackend, RenderMode
from autotrace_ai.simulation.observation import IdealLeadObservationProcessor
from autotrace_ai.simulation.runner import RunOutcome, run_scenario
from autotrace_ai.storage.layout import StoreLayout
from autotrace_ai.storage.private import GroundTruthStore, PlanEntry
from autotrace_ai.storage.public import PublicStore, StoreSettingsError
from autotrace_ai.telemetry.metadata import experiment_metadata, simulation_result
from autotrace_ai.training.diagnosis import train_diagnosis_model

EXIT_OK = 0
EXIT_SIMULATION_FAILED = 1
EXIT_INVALID_INPUT = 2
EXIT_NOT_SATISFIED = 3
"""A regression suite ran correctly and the candidate does not satisfy it."""

DEFAULT_STORE = Path("data/store")
"""Default experiment store of the dataset commands (git-ignored)."""


def _add_failed_run_arguments(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("scenario", type=Path, nargs="?", help="scenario JSON file")
    parser.add_argument(
        "--fault",
        type=Path,
        action="append",
        default=[],
        help="synthetic fault to inject into the original run; repeat for several components",
    )
    parser.add_argument("--store", type=Path, help="experiment store that holds the failed run")
    parser.add_argument("--run", help="run identifier in that store")


def _add_regression_parser(
    commands: "argparse._SubParsersAction[argparse.ArgumentParser]",
) -> None:
    parser = commands.add_parser(
        "regression",
        help="export and run regression tests of versions of the driving software",
        description="Regression tests run one scenario with a baseline and a candidate "
        "version and classify what changed. A simulated safety failure of a defective "
        "baseline is expected; the exit code says whether the candidate satisfies the suite.",
    )
    actions = parser.add_subparsers(dest="action", required=True)
    run = actions.add_parser(
        "run",
        help="run the regression cases against a baseline and a candidate version",
        description="Exit code 0: the candidate satisfies every case. 3: a failure persists "
        "or is new. 1: a comparison is invalid. 2: unusable input.",
    )
    run.add_argument(
        "--cases",
        type=Path,
        default=Path("regression/cases"),
        help="folder of case definitions (default: regression/cases)",
    )
    run.add_argument(
        "--candidate",
        type=Path,
        default=Path("configs/systems/acc_v1_2.json"),
        help="version under test (default: the corrected version, configs/systems/acc_v1_2.json)",
    )
    run.add_argument(
        "--baseline", type=Path, help="version to compare with (default: each case's recorded one)"
    )
    run.add_argument(
        "--output",
        type=Path,
        default=Path("data/regression"),
        help="folder for the results (default: data/regression)",
    )
    export = actions.add_parser(
        "export",
        help="turn a minimized failure, or a passed scenario, into a regression case",
        description="Runs the scenario once more and writes a definition only if the version "
        "shows the minimized failure, or passes in the case of --nominal.",
    )
    source = export.add_mutually_exclusive_group(required=True)
    source.add_argument("--minimization", type=Path, help="result folder of `minimize`")
    source.add_argument("--nominal", type=Path, help="scenario file that the version passes")
    export.add_argument(
        "--system",
        type=Path,
        help="version of the driving software (default: the one that was minimized)",
    )
    export.add_argument("--name", required=True, help="name of the case and its file")
    export.add_argument("--description", default="", help="what the case guards")
    export.add_argument(
        "--output",
        type=Path,
        default=Path("regression/cases"),
        help="folder for the definition (default: regression/cases)",
    )


def _add_minimize_parser(
    commands: "argparse._SubParsersAction[argparse.ArgumentParser]",
) -> None:
    defaults = MinimizationConfig()
    parser = commands.add_parser(
        "minimize",
        help="shrink the scenario of a failed run while the same failure is preserved",
        description="Reproduce a failed run, then remove optional traffic, events and "
        "configuration by delta debugging. A simplification is kept only if the same "
        "requirements are violated with the same vehicle after the same event. The defect, "
        "controller and seed never change. Give a scenario file, optionally with synthetic "
        "faults, or a run of an experiment store.",
    )
    _add_failed_run_arguments(parser)
    parser.add_argument(
        "--budget",
        type=int,
        default=defaults.max_simulations,
        help="most simulations to run, the reproduction included (default: %(default)s)",
    )
    parser.add_argument(
        "--timing-tolerance",
        type=float,
        metavar="S",
        default=defaults.timing_tolerance_s,
        help="largest accepted shift of the failure in seconds (default: %(default)s)",
    )
    parser.add_argument(
        "--numbers",
        action="store_true",
        help="afterwards also round positions, speeds, times and rates within fixed bounds",
    )
    parser.add_argument(
        "--numbers-budget",
        type=int,
        default=defaults.max_numeric_simulations,
        help="most simulations for --numbers; also counts towards --budget (default: %(default)s)",
    )
    parser.add_argument(
        "--system",
        type=Path,
        help="version of the driving software that ran the scenario file (configs/systems)",
    )
    parser.add_argument("--export", type=Path, help="also write the minimized scenario here")
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("data/minimizations"),
        help="folder for the results (default: data/minimizations)",
    )
    parser.add_argument(
        "--rerun", action="store_true", help="simulate again even if the result is stored"
    )


def _add_investigate_parser(
    commands: "argparse._SubParsersAction[argparse.ArgumentParser]",
) -> None:
    parser = commands.add_parser(
        "investigate",
        help="test failure hypotheses of a failed run by counterfactual simulation",
        description="Reproduce a failed run, then re-run its unchanged scenario with single "
        "components restored to nominal, and report which repairs remove the failure. The "
        "investigation never sees which fault was injected. Give a scenario file, optionally "
        "with synthetic faults, or a run of an experiment store.",
    )
    _add_failed_run_arguments(parser)
    parser.add_argument(
        "--strategy",
        choices=[s.value for s in InvestigationStrategy],
        default=InvestigationStrategy.RULE_GUIDED.value,
        help="order of the tests (default: rule_guided)",
    )
    parser.add_argument(
        "--strategy-seed", type=int, default=0, help="seed of the random strategy (default: 0)"
    )
    parser.add_argument(
        "--budget",
        type=int,
        default=InvestigationConfig().max_simulations,
        help="most simulations to run, the reproduction included (default: %(default)s)",
    )
    parser.add_argument(
        "--pairs",
        action="store_true",
        help="also repair pairs of components if no single repair removes the failure",
    )
    parser.add_argument(
        "--larger-gap",
        type=float,
        metavar="M",
        help="also run an easier scenario with this much more initial gap, as context",
    )
    parser.add_argument(
        "--gentler-braking",
        type=float,
        metavar="FACTOR",
        help="also run an easier scenario with traffic braking scaled by this factor below 1",
    )
    parser.add_argument(
        "--stop-at-first-support",
        action="store_true",
        help="stop once a repair removes the failure; other components stay untested",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("data/investigations"),
        help="folder for the results (default: data/investigations)",
    )
    parser.add_argument(
        "--rerun", action="store_true", help="simulate again even if the result is stored"
    )


def _add_agent_parser(commands: "argparse._SubParsersAction[argparse.ArgumentParser]") -> None:
    parser = commands.add_parser(
        "agent",
        help="investigate recorded runs on request, with evidence for every finding",
        description="The agent reads the public half of a store and tests hypotheses by "
        "counterfactual simulation. It never sees injected faults. The default mode needs no "
        "language model; --mode llm reads the variables described in .env.example.",
    )
    actions = parser.add_subparsers(dest="action", required=True)
    ask = actions.add_parser("ask", help="answer one request")
    ask.add_argument("request", help="what to find out, in words")
    ask.add_argument(
        "--store",
        type=Path,
        default=Path("data/store"),
        help="experiment store with the recorded runs (default: data/store)",
    )
    ask.add_argument(
        "--budget", type=int, help="most simulations (default: MAX_INVESTIGATION_RUNS or 20)"
    )
    ask.add_argument(
        "--approve",
        choices=["ask", "always", "never"],
        default="ask",
        help="expensive experiments: ask on the terminal, or answer in advance (default: ask; "
        "without a terminal that means never)",
    )
    ask.add_argument(
        "--output",
        type=Path,
        default=Path("data/agent"),
        help="folder for the results (default: data/agent)",
    )
    evaluate = actions.add_parser(
        "evaluate",
        help="score the agent on a set of questions",
        description="Exit code 0: every expectation was met. 3: some were not.",
    )
    evaluate.add_argument(
        "--questions",
        type=Path,
        default=Path("configs/agent/evaluation_v1.json"),
        help="question set (default: configs/agent/evaluation_v1.json)",
    )
    evaluate.add_argument("--report", type=Path, help="also write the result here as Markdown")
    for action in (ask, evaluate):
        action.add_argument(
            "--mode",
            choices=[p.value for p in PolicyKind],
            default=PolicyKind.DETERMINISTIC.value,
            help="who makes the choices (default: deterministic)",
        )
        action.add_argument("--model", help="language model (default: LLM_MODEL)")
        action.add_argument(
            "--regression-dir",
            type=Path,
            default=Path("data/regression"),
            help="results of `regression run` (default: data/regression)",
        )


def _add_dashboard_parser(
    commands: "argparse._SubParsersAction[argparse.ArgumentParser]",
) -> None:
    dashboard = commands.add_parser(
        "dashboard",
        help="open the engineering dashboard in the browser",
        description="Starts the Streamlit dashboard for this machine only. Run it in the project "
        "folder. Stop it with Ctrl+C.",
    )
    dashboard.add_argument("--port", type=int, default=8501, help="port (default: 8501)")
    dashboard.add_argument("--no-browser", action="store_true", help="do not open a browser window")
    dashboard.add_argument(
        "--address",
        default="127.0.0.1",
        help="address to listen on (default: 127.0.0.1). There is no login: use another address "
        "only in a container or behind an access control",
    )


def _add_release_parsers(
    commands: "argparse._SubParsersAction[argparse.ArgumentParser]",
) -> None:
    demo = commands.add_parser(
        "quick-demo",
        help="run the complete workflow on the sample data",
        description="Simulate, judge, diagnose, investigate, minimize, export and check a "
        "regression case and ask the agent. Works offline. Run it in the project folder.",
    )
    demo.add_argument(
        "--output",
        type=Path,
        default=Path("data/quick_demo"),
        help="folder for the results (default: data/quick_demo)",
    )
    release = commands.add_parser(
        "release-benchmark",
        help="measure every part of the project on fresh scenarios",
        description="Generates missing datasets, evaluates each part and writes a Markdown "
        "report. Finished sections are stored and used again. Reads fault labels.",
    )
    release.add_argument("--store", type=Path, default=Path("data/store"), help="experiment store")
    release.add_argument(
        "--output", type=Path, default=Path("data/release"), help="folder for section results"
    )
    release.add_argument(
        "--report", type=Path, default=Path("benchmarks/release_results.md"), help="report file"
    )
    release.add_argument(
        "--training-recipe", type=Path, default=Path("configs/datasets/large_v1.json")
    )
    release.add_argument(
        "--test-recipe", type=Path, default=Path("configs/datasets/release_test_v1.json")
    )
    release.add_argument("--workers", type=int, default=2, help="processes (default: 2)")
    release.add_argument(
        "--only", nargs="+", metavar="SECTION", help="run these sections only, for example agent"
    )
    release.add_argument("--rerun", action="store_true", help="measure stored sections again")


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="autotrace-ai", description=__doc__.splitlines()[0])
    commands = parser.add_subparsers(dest="command", required=True)
    simulate = commands.add_parser(
        "simulate",
        help="run one scenario headless in HighwayEnv",
        description="Run one scenario headless in HighwayEnv with a simulation-only "
        "controller. No fault is injected and no safety metrics are computed.",
    )
    simulate.add_argument("scenario", type=Path, nargs="?", help="scenario JSON file")
    simulate.add_argument(
        "--scenario",
        dest="scenario_option",
        type=Path,
        metavar="SCENARIO",
        help="scenario JSON file, as an alternative to the positional argument",
    )
    simulate.add_argument(
        "--controller",
        choices=("acc_aeb", "constant"),
        default="acc_aeb",
        help="acc_aeb: adaptive cruise with AEB, tuned by the scenario's controller "
        "parameters; constant: open-loop constant acceleration (default: acc_aeb)",
    )
    simulate.add_argument(
        "--controller-parameters",
        type=Path,
        metavar="FILE",
        help="replace the scenario's controller tuning with this JSON file, for example "
        "configs/controllers/v1_clean.json",
    )
    simulate.add_argument(
        "--acceleration-mps2",
        type=float,
        default=0.0,
        help="command for --controller constant, in m/s² (default: 0)",
    )
    simulate.add_argument("--seed", type=int, help="override the scenario seed")
    simulate.add_argument(
        "--plot", type=Path, help="write a PNG telemetry plot (speed, gap, acceleration, state)"
    )
    simulate.add_argument("--gif", type=Path, help="write an animated GIF of the run here")
    simulate.add_argument(
        "--gif-every",
        type=int,
        default=2,
        help="render every N-th control step into the GIF (default: 2)",
    )

    compare_parser = commands.add_parser(
        "compare",
        help="run a scenario nominally and with a synthetic fault, and compare",
        description="Run one scenario twice with the same seed and controller: once "
        "nominally and once with a synthetic fault. Reports observed behaviour only; "
        "no safety verdicts are computed.",
    )
    compare_parser.add_argument("scenario", type=Path, nargs="?", help="scenario JSON file")
    compare_parser.add_argument(
        "--scenario",
        dest="scenario_option",
        type=Path,
        metavar="SCENARIO",
        help="scenario JSON file, as an alternative to the positional argument",
    )
    compare_parser.add_argument(
        "--fault", type=Path, required=True, help="fault JSON file, e.g. configs/faults/*.json"
    )
    compare_parser.add_argument(
        "--restore",
        action="append",
        choices=[component.value for component in Component],
        default=[],
        metavar="COMPONENT",
        help="keep this component nominal in the fault run; repeatable. One of: "
        + ", ".join(component.value for component in Component),
    )
    compare_parser.add_argument("--seed", type=int, help="override the scenario seed")
    compare_parser.add_argument(
        "--plot", type=Path, help="write a PNG comparing the nominal and the fault run"
    )

    evaluate_parser = commands.add_parser(
        "evaluate",
        help="run a scenario and judge it with the deterministic safety oracle",
        description="Run one scenario, optionally with a synthetic fault, record its "
        "telemetry and judge it from true kinematics: safety metrics, requirement "
        "outcomes, the verdict PASS, FAIL or INVALID, and the failure signature. "
        "Every threshold is a project-specific research assumption.",
    )
    evaluate_parser.add_argument("scenario", type=Path, nargs="?", help="scenario JSON file")
    evaluate_parser.add_argument(
        "--scenario",
        dest="scenario_option",
        type=Path,
        metavar="SCENARIO",
        help="scenario JSON file, as an alternative to the positional argument",
    )
    evaluate_parser.add_argument(
        "--fault", type=Path, help="fault JSON file; without it the run is nominal"
    )
    evaluate_parser.add_argument(
        "--restore",
        action="append",
        choices=[component.value for component in Component],
        default=[],
        metavar="COMPONENT",
        help="keep this component nominal; repeatable",
    )
    evaluate_parser.add_argument("--seed", type=int, help="override the scenario seed")
    evaluate_parser.add_argument(
        "--requirements",
        type=Path,
        metavar="FILE",
        help="judge against this requirement set (JSON) instead of the scenario's own, "
        "for example configs/safety/requirements_extended.json",
    )
    evaluate_parser.add_argument(
        "--config",
        type=Path,
        metavar="FILE",
        help="safety oracle settings (JSON); default: the built-in eval_v1, also in "
        "configs/safety/eval_v1.json",
    )
    evaluate_parser.add_argument(
        "--plot", type=Path, help="write a PNG trace plot with the safety evaluation"
    )

    generate = commands.add_parser(
        "generate-dataset",
        help="generate or resume a synthetic dataset of paired experiments",
        description="Plan a dataset from a recipe (sampled base scenarios, variants, "
        "nominal and faulty paired runs, grouped partitions) and execute its pending "
        "runs into an experiment store. Calling it again with the same recipe resumes; "
        "stored runs are never simulated twice. Faults are synthetic research constructs.",
    )
    generate.add_argument("config", type=Path, help="dataset recipe JSON, e.g. configs/datasets/")
    generate.add_argument(
        "--store",
        type=Path,
        default=DEFAULT_STORE,
        help=f"experiment store directory (default: {DEFAULT_STORE.as_posix()})",
    )
    generate.add_argument(
        "--max-runs", type=int, metavar="N", help="execute at most N runs in this call"
    )
    generate.add_argument(
        "--retry-failed", action="store_true", help="execute runs whose simulation failed again"
    )
    generate.add_argument(
        "--allow-large",
        action="store_true",
        help=f"accept a plan of more than {DEFAULT_MAX_PLANNED_RUNS} runs; estimate its "
        "time with dataset-summary on a smaller dataset first",
    )
    generate.add_argument(
        "--quiet", action="store_true", help="do not print a line per executed run"
    )

    summary_parser = commands.add_parser(
        "dataset-summary",
        help="summarise, and optionally validate, a stored dataset",
        description="Print a stored dataset's counts, fault and verdict distributions, "
        "partitions, runtime and storage, with linear estimates for larger batches. The "
        "report shows ground truth.",
    )
    summary_parser.add_argument(
        "--store",
        type=Path,
        default=DEFAULT_STORE,
        help=f"experiment store directory (default: {DEFAULT_STORE.as_posix()})",
    )
    summary_parser.add_argument(
        "--dataset", help="dataset name; may be left out when the store holds one dataset"
    )
    summary_parser.add_argument(
        "--validate", action="store_true", help="also check the dataset's integrity"
    )
    summary_parser.add_argument(
        "--deep",
        action="store_true",
        help="with --validate, also re-read every true-state trace and compare its digest",
    )
    features_parser = commands.add_parser(
        "extract-features",
        help="compute the versioned feature tables of a stored dataset",
        description="Compute the restricted features (public telemetry only) of a stored "
        "dataset, and optionally the simulator-assisted features (true kinematics), and "
        "store them with their manifests. A current table is re-used.",
    )
    features_parser.add_argument(
        "--store",
        type=Path,
        default=DEFAULT_STORE,
        help=f"experiment store directory (default: {DEFAULT_STORE.as_posix()})",
    )
    features_parser.add_argument(
        "--dataset", help="dataset name; may be left out when the store holds one dataset"
    )
    features_parser.add_argument(
        "--assisted",
        action="store_true",
        help="also compute the simulator-assisted features (stored in the ground-truth half)",
    )
    features_parser.add_argument(
        "--recompute", action="store_true", help="extract again even if a table is current"
    )
    cluster_parser = commands.add_parser(
        "cluster",
        help="cluster failed runs and evaluate the unsupervised assignments",
        description="Run K-Means and/or HDBSCAN over failed runs using restricted "
        "controller-accessible features and/or simulator-assisted features. Hidden "
        "fault labels are used only by the benchmark evaluator, never for fitting or "
        "parameter selection.",
    )
    cluster_parser.add_argument(
        "--store",
        type=Path,
        default=DEFAULT_STORE,
        help=f"experiment store directory (default: {DEFAULT_STORE.as_posix()})",
    )
    cluster_parser.add_argument(
        "--dataset", help="dataset name; may be left out when the store holds one dataset"
    )
    cluster_parser.add_argument(
        "--feature-set",
        choices=("restricted", "assisted", "both"),
        default="both",
        help="feature set to cluster (default: both)",
    )
    cluster_parser.add_argument(
        "--method",
        choices=("kmeans", "hdbscan", "both"),
        default="both",
        help="clustering method (default: both)",
    )
    cluster_parser.add_argument(
        "--report",
        type=Path,
        default=Path("benchmarks/clustering_results.md"),
        help="Markdown benchmark report path",
    )
    cluster_parser.add_argument(
        "--plots",
        type=Path,
        default=Path("benchmarks/figures"),
        help="directory for PCA, profile and representative telemetry plots",
    )
    autoencoder_parser = commands.add_parser(
        "autoencoder",
        help="train an optional PyTorch telemetry autoencoder and cluster embeddings",
        description="Train a CPU 1D convolutional autoencoder over event-aligned "
        "telemetry, extract latent embeddings, cluster failed runs, and compare "
        "the actual metrics with engineered-feature clustering. Requires the optional "
        "cpu extra: uv run --extra cpu autotrace-ai autoencoder ...",
    )
    autoencoder_parser.add_argument(
        "--store",
        type=Path,
        default=DEFAULT_STORE,
        help=f"experiment store directory (default: {DEFAULT_STORE.as_posix()})",
    )
    autoencoder_parser.add_argument(
        "--dataset", help="dataset name; may be left out when the store holds one dataset"
    )
    autoencoder_parser.add_argument(
        "--input",
        choices=("restricted", "assisted", "both"),
        default="both",
        help="telemetry input configuration (default: both)",
    )
    autoencoder_parser.add_argument(
        "--method",
        choices=("kmeans", "hdbscan", "both"),
        default="both",
        help="embedding clustering method (default: both)",
    )
    autoencoder_parser.add_argument(
        "--epochs",
        type=int,
        default=300,
        help="maximum training epochs; training stops earlier once the validation loss "
        "no longer improves (default: 300)",
    )
    autoencoder_parser.add_argument(
        "--latent-dim", type=int, default=24, help="latent dimensions (default: 24)"
    )
    autoencoder_parser.add_argument(
        "--batch-size", type=int, default=64, help="training batch size (default: 64)"
    )
    autoencoder_parser.add_argument(
        "--seeds",
        type=int,
        nargs="+",
        default=[0, 1, 2],
        help="training seeds; the report shows their mean and range. Checkpoint, embeddings, "
        "plots and stored assignments come from the first (default: 0 1 2)",
    )
    autoencoder_parser.add_argument(
        "--checkpoint-dir",
        type=Path,
        default=Path("benchmarks/checkpoints"),
        help="checkpoint and embedding output directory",
    )
    autoencoder_parser.add_argument(
        "--report",
        type=Path,
        default=Path("benchmarks/telemetry_autoencoder_results.md"),
        help="Markdown comparison report path",
    )
    autoencoder_parser.add_argument(
        "--plots",
        type=Path,
        default=Path("benchmarks/autoencoder_figures"),
        help="training, reconstruction and latent-embedding plot directory",
    )
    _add_investigate_parser(commands)
    _add_minimize_parser(commands)
    _add_agent_parser(commands)
    _add_dashboard_parser(commands)
    _add_release_parsers(commands)
    _add_regression_parser(commands)
    for command, summary, description in (
        (
            "train-diagnosis",
            "train the supervised diagnosis model",
            "Train a classifier of failure mechanisms on the development failures of a "
            "dataset. Reads the fault labels of development runs and of no others.",
        ),
        (
            "diagnose",
            "rank failure hypotheses of failed runs",
            "Rank candidate mechanisms for every failed run from public data, with the "
            "trained model and with the label-free baseline, and store the diagnoses.",
        ),
        (
            "score-diagnosis",
            "score stored diagnoses against the hidden labels",
            "Compare stored diagnoses of validation and held-out evaluation failures with "
            "the injected faults, and write a Markdown report.",
        ),
    ):
        diagnosis_parser = commands.add_parser(command, help=summary, description=description)
        diagnosis_parser.add_argument(
            "--store",
            type=Path,
            default=DEFAULT_STORE,
            help=f"experiment store directory (default: {DEFAULT_STORE.as_posix()})",
        )
        diagnosis_parser.add_argument(
            "--dataset", help="dataset name; may be left out when the store holds one dataset"
        )
        if command == "diagnose":
            diagnosis_parser.add_argument(
                "--method",
                choices=["both", *(m.value for m in DiagnosisMethod)],
                default="both",
                help="method (default: both). label_free needs a passing development run of every "
                "scenario type",
            )
            diagnosis_parser.add_argument("--run", help="also print the hypotheses of this run")
        if command == "score-diagnosis":
            diagnosis_parser.add_argument(
                "--report",
                type=Path,
                default=Path("benchmarks/diagnosis_results.md"),
                help="Markdown report path",
            )

    strategy_parser = commands.add_parser(
        "strategy-benchmark",
        help="compare learned and rule-based orders of counterfactual tests",
        description="Investigate every development failure of a dataset and fresh test "
        "failures exhaustively, train a strategy on the former and compare all strategies "
        "on the latter. Needs `train-diagnosis` first. Simulated evidence is cached.",
    )
    strategy_parser.add_argument(
        "--store",
        type=Path,
        default=DEFAULT_STORE,
        help=f"experiment store with the training dataset (default: {DEFAULT_STORE.as_posix()})",
    )
    strategy_parser.add_argument(
        "--dataset", help="training dataset; may be left out when the store holds one dataset"
    )
    strategy_parser.add_argument(
        "--test-recipe",
        type=Path,
        default=Path("configs/datasets/strategy_test_v1.json"),
        help="recipe of the fresh test scenarios",
    )
    strategy_parser.add_argument(
        "--output",
        type=Path,
        default=Path("data/strategy_benchmark"),
        help="directory for the simulated evidence; it contains hidden information",
    )
    strategy_parser.add_argument(
        "--report",
        type=Path,
        default=Path("benchmarks/strategy_results.md"),
        help="Markdown report path",
    )
    strategy_parser.add_argument(
        "--workers", type=int, default=1, help="simulator processes (default: 1)"
    )
    strategy_parser.add_argument(
        "--development-only",
        action="store_true",
        help="stop after the development failures, without simulating or scoring the test set",
    )
    return parser


def _with_seed(scenario: ScenarioConfig, seed: int) -> ScenarioConfig:
    data = scenario.model_dump(mode="json")
    data["simulation"]["seed"] = seed
    return ScenarioConfig.model_validate(data)


def _with_parameters(scenario: ScenarioConfig, parameters: ControllerParameters) -> ScenarioConfig:
    data = scenario.model_dump(mode="json")
    data["controller"]["parameters"] = parameters.model_dump(mode="json")
    return ScenarioConfig.model_validate(data)


def _controller(args: argparse.Namespace) -> DrivingController:
    if args.controller == "constant":
        return ConstantAccelerationController(args.acceleration_mps2)
    return AccAebController()


def _controller_lines(outcome: RunOutcome) -> list[str]:
    known = [
        (sample.time_s, sample.controller_status)
        for sample in outcome.samples
        if sample.controller_status is not None
    ]
    if len(known) != len(outcome.samples):
        return []
    states: list[str] = []
    for time_s, status in known:
        if not states or not states[-1].endswith(status.state.value):
            states.append(f"{time_s:.1f} s {status.state.value}")
    aeb_times = [time_s for time_s, status in known if status.aeb_active]
    aeb = f"active from {aeb_times[0]:.1f} s" if aeb_times else "not activated"
    return [f"states        : {', '.join(states)}", f"AEB           : {aeb}"]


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
        f"controller    : {scenario.controller.controller_type} "
        f"{scenario.controller.parameters.name}, "
        f"set speed {scenario.controller.desired_speed_mps:g} m/s",
        f"control steps : {len(outcome.samples)} recorded states",
        f"trace digest  : {outcome.trace_digest}",
        f"final ego     : position {final.ego.position_m:.2f} m, "
        f"speed {final.ego.speed_mps:.2f} m/s, lane {final.ego.lane_index}",
    ]
    lines.extend(
        f"final actor   : {actor.actor_id}, position {actor.position_m:.2f} m, "
        f"speed {actor.speed_mps:.2f} m/s, lane {actor.lane_index}"
        for actor in final.actors
    )
    lines.extend(_controller_lines(outcome))
    lines.append(
        "note          : simulation-only controller; no safety metrics computed "
        "(use evaluate for them)"
    )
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


def _scenario_path(args: argparse.Namespace) -> Path | None:
    """Return the scenario file given positionally or with ``--scenario``, if exactly one."""
    given = {path for path in (args.scenario, args.scenario_option) if path is not None}
    return given.pop() if len(given) == 1 else None


def _simulate(args: argparse.Namespace) -> int:
    if args.gif_every < 1:
        print("error: --gif-every must be at least 1", file=sys.stderr)
        return EXIT_INVALID_INPUT
    scenario_path = _scenario_path(args)
    if scenario_path is None:
        print(
            "error: give one scenario file, either positionally or with --scenario",
            file=sys.stderr,
        )
        return EXIT_INVALID_INPUT
    try:
        scenario = load_scenario(scenario_path)
        if args.seed is not None:
            scenario = _with_seed(scenario, args.seed)
        if args.controller_parameters is not None:
            scenario = _with_parameters(
                scenario, load_json(args.controller_parameters, ControllerParameters)
            )
        controller = _controller(args)
    except FileNotFoundError as exc:
        print(f"error: file not found: {exc.filename}", file=sys.stderr)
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

    if args.plot is not None:
        from autotrace_ai.simulation.plots import plot_run  # loads matplotlib only when asked

        plot_run(scenario, outcome, args.plot, title=f"{scenario.name}: telemetry")
        print(f"plot          : {args.plot}")
    if args.gif is not None:
        _write_gif(frames, args.gif, scenario.simulation.control_period_s * args.gif_every)
        print(f"gif           : {args.gif} ({len(frames)} frames)")
    return EXIT_OK


def _describe_fault(fault: FaultConfig) -> str:
    if fault.fault_type is FaultType.NOMINAL:
        return "F00 nominal (no fault)"
    if fault.bias_m is not None:
        severity = f"bias {fault.bias_m:+g} m"
    else:
        severity = f"delay {fault.delay_s:g} s"
    return (
        f"{fault.fault_type.code} {fault.fault_type.value}, {severity}, "
        f"active from {fault.activation_time_s:g} s"
    )


def _format(value: float | None, unit: str, *, at: float | None = None) -> str:
    if value is None:
        return "-"
    text = f"{value:.2f} {unit}"
    return text if at is None else f"{text} at {at:.2f} s"


def _behaviour_rows(observed: ObservedBehaviour) -> list[str]:
    ending = (
        f"collision at {observed.collision_time_s:.2f} s"
        if observed.collision_time_s is not None
        else observed.termination
    )
    return [
        ending,
        _format(observed.min_true_gap_m, "m", at=observed.min_true_gap_time_s),
        "not activated"
        if observed.aeb_first_time_s is None
        else f"from {observed.aeb_first_time_s:.2f} s",
        _format(observed.final_ego_speed_mps, "m/s"),
        _format(observed.max_distance_error_m, "m"),
        _format(observed.max_relative_speed_error_mps, "m/s"),
        _format(observed.max_actuation_error_mps2, "m/s^2"),
    ]


def _comparison_lines(comparison: PairComparison) -> list[str]:
    labels = [
        "termination",
        "min true gap",
        "AEB",
        "final ego speed",
        "max |gap error|",
        "max |rel. speed error|",
        "max |actuation error|",
    ]
    nominal = _behaviour_rows(comparison.nominal)
    faulty = _behaviour_rows(comparison.faulty)
    width = max(len(text) for text in nominal) + 2
    lines = [f"{'':24}{'nominal':<{width}}fault"]
    lines.extend(
        f"{label:<24}{a:<{width}}{b}" for label, a, b in zip(labels, nominal, faulty, strict=True)
    )
    if comparison.identical:
        lines.append("effect        : none; the two runs are bit-identical")
    else:
        lines.append(
            "first effect  : controller signals differ from "
            f"{_format(comparison.first_signal_difference_time_s, 's')}, vehicle states from "
            f"{_format(comparison.first_state_difference_time_s, 's')}"
        )
    return lines


def _compare(args: argparse.Namespace) -> int:
    scenario_path = _scenario_path(args)
    if scenario_path is None:
        print(
            "error: give one scenario file, either positionally or with --scenario",
            file=sys.stderr,
        )
        return EXIT_INVALID_INPUT
    try:
        scenario = load_scenario(scenario_path)
        if args.seed is not None:
            scenario = _with_seed(scenario, args.seed)
        fault = load_json(args.fault, FaultConfig)
        intervention = Intervention(restore_nominal=tuple(Component(c) for c in args.restore))
    except FileNotFoundError as exc:
        print(f"error: file not found: {exc.filename}", file=sys.stderr)
        return EXIT_INVALID_INPUT
    except ValidationError as exc:
        print(f"error: invalid input:\n{exc}", file=sys.stderr)
        return EXIT_INVALID_INPUT

    started = time.perf_counter()
    try:
        with HighwayEnvBackend() as backend:
            pair = run_pair(
                scenario,
                fault,
                backend,
                nominal_run_id="cmp-a",
                fault_run_id="cmp-b",
                intervention=intervention,
            )
    except ScenarioFeasibilityError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return EXIT_INVALID_INPUT
    except SimulationError as exc:
        cause = f" ({exc.__cause__!r})" if exc.__cause__ else ""
        print(f"error: simulation failed: {exc}{cause}", file=sys.stderr)
        return EXIT_SIMULATION_FAILED
    comparison = compare(pair)
    restored = ", ".join(c.value for c in intervention.restore_nominal) or "none"
    lines = [
        f"scenario      : {scenario.name} ({scenario.scenario_type.value})",
        f"scenario hash : {scenario.scenario_hash()} (same for both runs)",
        f"seed          : {scenario.simulation.seed} (same for both runs)",
        f"fault         : {_describe_fault(fault)}",
        f"restored      : {restored}",
        "",
        *_comparison_lines(comparison),
        f"trace digest  : nominal {pair.nominal.outcome.trace_digest[:16]}, "
        f"fault {pair.faulty.outcome.trace_digest[:16]}",
        "note          : synthetic fault, a research construct; observations only, "
        "no safety verdicts",
        f"wall time     : {time.perf_counter() - started:.2f} s",
    ]
    print("\n".join(lines))
    if args.plot is not None:
        from autotrace_ai.simulation.plots import plot_pair

        plot_pair(
            scenario,
            pair.nominal.outcome,
            pair.faulty.outcome,
            args.plot,
            title=f"{scenario.name}: nominal vs. fault",
            fault_description=_describe_fault(fault)
            + ("" if restored == "none" else f", restored: {restored}"),
        )
        print(f"plot          : {args.plot}")
    return EXIT_OK


def _signature_lines(signature: FailureSignature) -> list[str]:
    actor = signature.affected_actor_id or "none"
    lines = [
        f"failure mode  : {signature.failure_mode.value}, affected actor {actor}, "
        f"violated {', '.join(signature.violated_requirement_ids)}",
        "event pattern :",
    ]
    for event in signature.event_pattern:
        parts = [event.kind.value]
        if event.requirement_id is not None:
            parts.append(event.requirement_id)
        if event.detail:
            parts.append(event.detail)
        if event.actor_id is not None:
            parts.append(f"({event.actor_id})")
        lines.append(f"  {event.time_s:6.2f} s  {' '.join(parts)}")
    return lines


def _evaluate(args: argparse.Namespace) -> int:
    scenario_path = _scenario_path(args)
    if scenario_path is None:
        print(
            "error: give one scenario file, either positionally or with --scenario",
            file=sys.stderr,
        )
        return EXIT_INVALID_INPUT
    try:
        scenario = load_scenario(scenario_path)
        if args.seed is not None:
            scenario = _with_seed(scenario, args.seed)
        fault = (
            FaultConfig(fault_type=FaultType.NOMINAL)
            if args.fault is None
            else load_json(args.fault, FaultConfig)
        )
        intervention = Intervention(restore_nominal=tuple(Component(c) for c in args.restore))
        requirement_set = (
            None if args.requirements is None else load_json(args.requirements, RequirementSet)
        )
        config = (
            SafetyEvaluationConfig()
            if args.config is None
            else load_json(args.config, SafetyEvaluationConfig)
        )
        spec = ExperimentSpec(scenario=scenario, fault=fault)
    except FileNotFoundError as exc:
        print(f"error: file not found: {exc.filename}", file=sys.stderr)
        return EXIT_INVALID_INPUT
    except ValidationError as exc:
        print(f"error: invalid input:\n{exc}", file=sys.stderr)
        return EXIT_INVALID_INPUT

    run_id = "eval-run"
    started = time.perf_counter()
    try:
        with HighwayEnvBackend() as backend:
            run = run_experiment(spec, backend, run_id=run_id, intervention=intervention)
            metadata = experiment_metadata(
                scenario,
                run_id=run_id,
                backend_name=backend.name,
                backend_version=backend.version,
            )
    except ScenarioFeasibilityError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return EXIT_INVALID_INPUT
    except SimulationError as exc:
        cause = f" ({exc.__cause__!r})" if exc.__cause__ else ""
        print(f"verdict       : INVALID (simulation failed: {exc}{cause})", file=sys.stderr)
        return EXIT_SIMULATION_FAILED
    outcome = run.outcome
    result = simulation_result(outcome, metadata)
    requirements = (
        scenario.safety_requirements if requirement_set is None else requirement_set.requirements
    )
    table, evaluation = evaluate_run(
        scenario,
        result,
        outcome.trace,
        outcome.signals,
        requirements=requirements,
        config=config,
    )
    simulation = scenario.simulation
    ending = (
        f"collision at {outcome.collision_time_s:.2f} s"
        if outcome.collision_time_s is not None
        else f"completed at {outcome.final_state.time_s:.2f} s"
    )
    source = "scenario" if requirement_set is None else f"set '{requirement_set.name}'"
    lines = [
        f"scenario      : {scenario.name} ({scenario.scenario_type.value})",
        f"scenario hash : {scenario.scenario_hash()}",
        f"seed          : {simulation.seed}",
    ]
    if args.fault is not None:
        restored = ", ".join(c.value for c in intervention.restore_nominal) or "none"
        lines.append(f"fault         : {_describe_fault(fault)}; restored: {restored}")
    lines += [
        f"telemetry     : {len(outcome.samples)} samples at "
        f"{1 / simulation.control_period_s:g} Hz (control period "
        f"{simulation.control_period_s:g} s)",
        f"termination   : {ending}",
        f"trace digest  : {outcome.trace_digest}",
        f"oracle        : {config.name} (settings hash {model_hash(config)[:16]})",
        f"requirements  : {source}",
        "",
        "safety metrics (from true kinematics):",
    ]
    if evaluation.metrics is not None:
        lines.extend(f"  {label:<24}: {text}" for label, text in metric_lines(evaluation.metrics))
    lines.append("requirements:")
    lines.extend(f"  {format_requirement(r)}" for r in evaluation.requirement_results)
    verdict = evaluation.verdict.value.upper()
    if evaluation.first_violation_time_s is not None:
        verdict += f" (first violation at {evaluation.first_violation_time_s:.2f} s)"
    lines.append(f"verdict       : {verdict}")
    lines.extend(f"invalid reason: {reason}" for reason in evaluation.invalid_reasons)
    signature = None if table is None else failure_signature(evaluation, table, result)
    if signature is not None:
        lines.extend(_signature_lines(signature))
    lines.append(
        "note          : thresholds are project-specific research assumptions; "
        "simulation-only controller"
        + ("; synthetic fault, a research construct" if args.fault is not None else "")
    )
    lines.append(f"wall time     : {time.perf_counter() - started:.2f} s")
    print("\n".join(lines))
    if args.plot is not None and table is not None:
        from autotrace_ai.telemetry.plots import plot_telemetry

        plot_telemetry(
            table,
            args.plot,
            title=f"{scenario.name}" + ("" if args.fault is None else f", {fault.fault_type.code}"),
            evaluation=evaluation,
            requirements=requirements,
            config=config,
            subtitle=f"seed {simulation.seed}, scenario hash {scenario.scenario_hash()[:12]}, "
            f"oracle {config.name}" + ("" if args.fault is None else f"; {_describe_fault(fault)}"),
        )
        print(f"plot          : {args.plot}")
    return EXIT_OK


def _generate_dataset(args: argparse.Namespace) -> int:
    try:
        config = load_json(args.config, DatasetConfig)
    except (OSError, ValidationError) as exc:
        print(f"error: cannot read the dataset recipe {args.config}: {exc}", file=sys.stderr)
        return EXIT_INVALID_INPUT

    def progress(
        number: int, total: int, entry: PlanEntry, status: PlanStatus, wall_time_s: float
    ) -> None:
        if not args.quiet:
            print(f"[{number:>4}/{total}] {entry.run_id}  {status.value:<9} {wall_time_s:6.2f} s")

    try:
        report = generate_dataset(
            args.store,
            config,
            HighwayEnvBackend,
            max_runs=args.max_runs,
            retry_failed=args.retry_failed,
            allow_large=args.allow_large,
            progress=progress,
        )
    except PlanTooLargeError as exc:
        print(f"error: {exc}; on the command line: --allow-large", file=sys.stderr)
        return EXIT_INVALID_INPUT
    except (DatasetConflictError, StoreSettingsError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return EXIT_INVALID_INPUT
    rejected = ", ".join(f"{name} {count}" for name, count in report.rejected_points.items())
    times = report.run_wall_times_s
    lines = [
        f"dataset       : {report.dataset} ({'resumed' if report.resumed else 'new'})",
        f"store         : {args.store}",
        f"planned runs  : {report.planned_runs} ({report.reused_runs} re-used from the store, "
        f"{report.duplicates_removed} duplicate plan entries removed)",
        f"rejected draws: {rejected}",
        f"executed      : {report.executed} ({report.failed} simulation failures)",
        f"pending       : {report.pending}",
    ]
    if times:
        lines.append(
            f"run time      : {sum(times):.1f} s, mean {sum(times) / len(times):.2f} s per run"
        )
    lines.append(f"wall time     : {report.wall_time_s:.1f} s")
    if report.pending:
        lines.append("note          : run the same command again to continue")
    print("\n".join(lines))
    return EXIT_SIMULATION_FAILED if report.failed else EXIT_OK


def _dataset_summary(args: argparse.Namespace) -> int:
    layout = StoreLayout(args.store)
    if not (layout.public_catalog.is_file() and layout.private_catalog.is_file()):
        print(f"error: no experiment store at {args.store}", file=sys.stderr)
        return EXIT_INVALID_INPUT
    with GroundTruthStore(args.store, read_only=True) as private:
        names = private.dataset_names()
    name = args.dataset
    if name is None:
        if len(names) != 1:
            print(
                f"error: the store holds {len(names)} datasets ({', '.join(names)}); "
                "choose one with --dataset",
                file=sys.stderr,
            )
            return EXIT_INVALID_INPUT
        name = names[0]
    if name not in names:
        print(f"error: no dataset {name!r} in {args.store}", file=sys.stderr)
        return EXIT_INVALID_INPUT
    print(format_summary(summarize(args.store, name)))
    if not args.validate:
        return EXIT_OK
    report = validate_dataset(args.store, name, deep=args.deep)
    depth = "deep" if args.deep else "shallow"
    if report.ok:
        print(f"validation       : OK ({report.checked_runs} runs, {depth})")
        return EXIT_OK
    print(f"validation       : {len(report.problems)} problems ({depth})")
    for problem in report.problems:
        print(f"  {problem}")
    return EXIT_SIMULATION_FAILED


def _print_feature_table(table: pd.DataFrame, manifest: FeatureTableManifest, path: Path) -> None:
    names = list(manifest.feature_names)
    missing = table[names].isna().mean()
    print(f"feature set      : {manifest.feature_set.value} ({len(names)} features)")
    print(f"pipeline version : {manifest.pipeline_version}, spec hash {manifest.spec_hash[:16]}")
    print(f"runs             : {manifest.run_count} ({len(manifest.skipped_run_ids)} skipped)")
    print(f"content hash     : {manifest.content_hash[:16]}")
    print(f"file             : {path.as_posix()}")
    partly = missing[missing > 0].sort_values(ascending=False)
    print(f"missing values   : {len(partly)} of {len(names)} features have NaN")
    for name, share in partly.items():
        print(f"  {name:<42}: {share:6.1%}")


def _extract_features(args: argparse.Namespace) -> int:
    layout = StoreLayout(args.store)
    if not layout.public_catalog.is_file():
        print(f"error: no experiment store at {args.store}", file=sys.stderr)
        return EXIT_INVALID_INPUT
    with PublicStore(args.store, read_only=True) as public:
        names = public.dataset_names()
    name = args.dataset
    if name is None:
        if len(names) != 1:
            print(
                f"error: the store holds {len(names)} datasets ({', '.join(names)}); "
                "choose one with --dataset",
                file=sys.stderr,
            )
            return EXIT_INVALID_INPUT
        name = names[0]
    if name not in names:
        print(f"error: no dataset {name!r} in {args.store}", file=sys.stderr)
        return EXIT_INVALID_INPUT
    print(f"dataset          : {name}")
    started = time.perf_counter()
    table, manifest = restricted_feature_table(args.store, name, recompute=args.recompute)
    _print_feature_table(table, manifest, table_path(layout, name, FeatureSet.RESTRICTED))
    if args.assisted:
        if not layout.private_dir.is_dir():
            print("error: the store has no ground-truth half", file=sys.stderr)
            return EXIT_INVALID_INPUT
        table, manifest = assisted_feature_table(args.store, name, recompute=args.recompute)
        _print_feature_table(table, manifest, table_path(layout, name, FeatureSet.ASSISTED))
    print(f"time             : {time.perf_counter() - started:.1f} s")
    return EXIT_OK


def _cluster(args: argparse.Namespace) -> int:
    if not args.store.is_dir():
        print(f"error: no experiment store at {args.store}", file=sys.stderr)
        return EXIT_INVALID_INPUT
    with PublicStore(args.store, read_only=True) as public:
        names = public.dataset_names()
    name = args.dataset
    if name is None:
        if len(names) != 1:
            print(
                f"error: the store holds {len(names)} datasets ({', '.join(names)}); "
                "choose one with --dataset",
                file=sys.stderr,
            )
            return EXIT_INVALID_INPUT
        name = names[0]
    if name not in names:
        print(f"error: no dataset {name!r} in {args.store}", file=sys.stderr)
        return EXIT_INVALID_INPUT
    feature_sets = (
        (ClusteringFeatureSet.RESTRICTED, ClusteringFeatureSet.ASSISTED)
        if args.feature_set == "both"
        else (ClusteringFeatureSet(args.feature_set),)
    )
    methods = (
        (ClusteringMethod.KMEANS, ClusteringMethod.HDBSCAN)
        if args.method == "both"
        else (ClusteringMethod(args.method),)
    )
    benchmarks = []
    for feature_set in feature_sets:
        if (
            feature_set is ClusteringFeatureSet.ASSISTED
            and not (args.store / "ground_truth").is_dir()
        ):
            print(
                "error: the store has no ground-truth half for assisted features",
                file=sys.stderr,
            )
            return EXIT_INVALID_INPUT
        for method in methods:
            print(f"clustering       : {feature_set.value} / {method.value}")
            if feature_set is ClusteringFeatureSet.RESTRICTED:
                table, _ = restricted_feature_table(args.store, name)
            else:
                table, _ = assisted_feature_table(args.store, name)
            try:
                result = cluster_dataset(args.store, name, feature_set, method, table)
            except ClusteringError as error:
                print(f"error: cannot cluster {name}: {error}", file=sys.stderr)
                return EXIT_INVALID_INPUT
            write_clustering_result(args.store, name, feature_set, method, result)
            benchmark = benchmark_clustering(args.store, name, result)
            write_benchmark(args.store, name, feature_set, method, benchmark)
            benchmarks.append(benchmark)
            prefix = args.plots / f"{feature_set.value}-{method.value}"
            write_pca_scatter(result, prefix.with_suffix(".pca.png"))
            write_cluster_profiles(result, prefix.with_suffix(".profiles.png"))
            write_representative_telemetry(args.store, result, args.plots)
    args.report.parent.mkdir(parents=True, exist_ok=True)
    command = (
        f"uv run autotrace-ai cluster --dataset {name} --feature-set {args.feature_set} "
        f"--method {args.method}"
    )
    args.report.write_text(render_report(tuple(benchmarks), command=command), encoding="utf-8")
    print(f"report           : {args.report}")
    return EXIT_OK


def _autoencoder(args: argparse.Namespace) -> int:
    try:
        from autotrace_ai.benchmarks.clustering import (
            AutoencoderRun,
            OutdatedBenchmarkError,
            benchmark_path,
            load_benchmark_json,
            render_autoencoder_report,
            write_embedding_benchmark,
        )
        from autotrace_ai.ml.assisted import assisted_sequence_loader
        from autotrace_ai.ml.autoencoder import (
            SequenceConfig,
            SequenceInputKind,
            clustering_feature_set,
            extract_embeddings,
            prepare_sequences,
            reconstruction_quality,
            train_autoencoder,
            write_embedding_result,
            write_reconstruction_plot,
            write_training_loss,
        )
        from autotrace_ai.ml.events import window_grid
    except ModuleNotFoundError:
        print(
            "error: PyTorch is not installed; run with: "
            "uv run --extra cpu autotrace-ai autoencoder ...",
            file=sys.stderr,
        )
        return EXIT_INVALID_INPUT
    if not args.store.is_dir():
        print(f"error: no experiment store at {args.store}", file=sys.stderr)
        return EXIT_INVALID_INPUT
    with PublicStore(args.store, read_only=True) as public:
        names = public.dataset_names()
    name = args.dataset
    if name is None:
        if len(names) != 1:
            print(
                f"error: the store holds {len(names)} datasets ({', '.join(names)}); "
                "choose one with --dataset",
                file=sys.stderr,
            )
            return EXIT_INVALID_INPUT
        name = names[0]
    if name not in names:
        print(f"error: no dataset {name!r} in {args.store}", file=sys.stderr)
        return EXIT_INVALID_INPUT
    input_kinds = (
        (SequenceInputKind.RESTRICTED, SequenceInputKind.ASSISTED)
        if args.input == "both"
        else (SequenceInputKind(args.input),)
    )
    methods = (
        (ClusteringMethod.KMEANS, ClusteringMethod.HDBSCAN)
        if args.method == "both"
        else (ClusteringMethod(args.method),)
    )
    # Read before training, so that an unusable file is reported at once.
    engineered = []
    for feature_set in ClusteringFeatureSet:
        for method in ClusteringMethod:
            path = benchmark_path(args.store, name, feature_set, method)
            if not path.is_file():
                continue
            try:
                engineered.append(load_benchmark_json(path))
            except OutdatedBenchmarkError as error:
                print(
                    f"error: {error}; run `autotrace-ai cluster --dataset {name}` again",
                    file=sys.stderr,
                )
                return EXIT_INVALID_INPUT
    seeds = list(dict.fromkeys(args.seeds))
    runs: list[AutoencoderRun] = []
    config_hashes: dict[str, str] = {}
    args.checkpoint_dir.mkdir(parents=True, exist_ok=True)
    for input_kind in input_kinds:
        if input_kind is SequenceInputKind.ASSISTED and not (args.store / "ground_truth").is_dir():
            print(
                "error: the store has no ground-truth half for assisted telemetry",
                file=sys.stderr,
            )
            return EXIT_INVALID_INPUT
        kind = input_kind.value
        config = SequenceConfig(
            input_kind=input_kind,
            latent_dim=args.latent_dim,
            batch_size=args.batch_size,
            max_epochs=args.epochs,
            seed=seeds[0],
        )
        config_hashes[kind] = sha256_hex(json.dumps(config.to_dict(), sort_keys=True))
        loader = None
        if input_kind is SequenceInputKind.ASSISTED:
            grid = window_grid(config.period_s, config.before_s, config.after_s)
            loader = assisted_sequence_loader(args.store, config.channels, grid)
        prepared = prepare_sequences(args.store, name, input_kind, config, assisted_loader=loader)
        feature_set = clustering_feature_set(input_kind)
        by_method: dict[ClusteringMethod, dict[int, ClusteringBenchmark]] = {m: {} for m in methods}
        for seed in seeds:
            first = seed == seeds[0]
            data = replace(prepared, config=replace(config, seed=seed))
            with tempfile.TemporaryDirectory() as scratch:
                folder = args.checkpoint_dir if first else Path(scratch)
                model, history, metadata = train_autoencoder(
                    data, folder / f"{kind}.pt", dataset=name
                )
            quality = reconstruction_quality(data, model)
            print(
                f"autoencoder      : {kind}, seed {seed}, {len(history.train_loss)} epochs, "
                f"held-out error {quality.model_mse:.3f} (flat line {quality.flat_line_mse:.3f})"
            )
            embeddings = extract_embeddings(data, model)
            if first:
                embeddings.to_parquet(
                    args.checkpoint_dir / f"{kind}.embeddings.parquet", engine="pyarrow", index=True
                )
                write_training_loss(history, args.plots / f"{kind}.loss.png")
                write_reconstruction_plot(
                    data,
                    model,
                    metadata.evaluation_run_ids[0],
                    args.plots / f"{kind}.reconstruction.png",
                )
            for method in methods:
                try:
                    result = cluster_dataset(args.store, name, feature_set, method, embeddings)
                except ClusteringError as error:
                    print(f"error: cannot cluster {name}: {error}", file=sys.stderr)
                    return EXIT_INVALID_INPUT
                by_method[method][seed] = benchmark_clustering(args.store, name, result)
                if first:
                    write_embedding_result(args.store, name, input_kind, method, result)
                    write_pca_scatter(result, args.plots / f"{kind}-{method.value}.latent.png")
            runs.append(
                AutoencoderRun(
                    input_kind=kind,
                    seed=seed,
                    epochs=len(history.train_loss),
                    best_epoch=history.best_epoch,
                    max_epochs=config.max_epochs,
                    runtime_s=metadata.runtime_s,
                    model_size_bytes=metadata.model_size_bytes,
                    inference_ms_per_run=metadata.inference_ms_per_run,
                    model_mse=quality.model_mse,
                    flat_line_mse=quality.flat_line_mse,
                    benchmarks=tuple(by_method[method][seed] for method in methods),
                )
            )
        for method in methods:
            write_embedding_benchmark(args.store, name, kind, method, by_method[method])
    args.report.parent.mkdir(parents=True, exist_ok=True)
    args.report.write_text(
        render_autoencoder_report(
            tuple(runs),
            tuple(engineered),
            dataset=name,
            command=(
                f"uv run --extra cpu autotrace-ai autoencoder --dataset {name} "
                f"--input {args.input} --method {args.method} --epochs {args.epochs} "
                f"--latent-dim {args.latent_dim} --batch-size {args.batch_size} "
                f"--seeds {' '.join(str(seed) for seed in seeds)}"
            ),
            config_hashes=config_hashes,
        ),
        encoding="utf-8",
    )
    print(f"report           : {args.report}")
    return EXIT_OK


def _investigation_config(args: argparse.Namespace) -> InvestigationConfig:
    changes = []
    if args.larger_gap is not None:
        changes.append(
            EnvironmentChange(
                kind=EnvironmentChangeKind.LARGER_INITIAL_GAP, gap_increase_m=args.larger_gap
            )
        )
    if args.gentler_braking is not None:
        changes.append(
            EnvironmentChange(
                kind=EnvironmentChangeKind.GENTLER_BRAKING, braking_scale=args.gentler_braking
            )
        )
    return InvestigationConfig(
        strategy=InvestigationStrategy(args.strategy),
        strategy_seed=args.strategy_seed,
        max_simulations=args.budget,
        test_pairs=args.pairs,
        environment_changes=tuple(changes),
        stop_at_first_support=args.stop_at_first_support,
    )


def _names_one_source(args: argparse.Namespace) -> bool:
    """Check that a failed run is given as a file or as a stored run, not both or neither."""
    from_file = args.scenario is not None and args.store is None and args.run is None
    from_store = (
        args.scenario is None and args.store is not None and args.run is not None and not args.fault
    )
    if from_file == from_store:
        print(
            "error: give either a scenario file, optionally with --fault, or --store and --run",
            file=sys.stderr,
        )
        return False
    return True


def _failed_run_source(
    args: argparse.Namespace,
) -> tuple[HiddenSetup, tuple[ObservedRun, SafetyEvaluation] | None]:
    """Return the hidden setup the arguments name, and the stored run if it is one."""
    if args.store is not None:
        if not args.store.is_dir():
            raise ValueError(f"no experiment store at {args.store}")
        setup, observed, evaluation = stored_run(args.store, args.run)
        return setup, (observed, evaluation)
    faults = tuple(load_json(path, FaultConfig) for path in args.fault)
    setup = HiddenSetup(
        scenario=load_scenario(args.scenario),
        faults=faults or (FaultConfig(fault_type=FaultType.NOMINAL),),
    )
    return setup, None


def _observed_failure(
    setup: HiddenSetup,
    original: tuple[ObservedRun, SafetyEvaluation] | None,
    backend: HighwayEnvBackend,
    action: str,
) -> tuple[tuple[ObservedRun, SafetyEvaluation], RunSummary]:
    """Return the original run, simulated if it is not stored, and its summary.

    Raises:
        NotAFailureError: If it did not fail.
    """
    original = original or observe_original(setup, backend)
    observed = original[0]
    if observed.verdict is not Verdict.FAIL or observed.result is None:
        raise NotAFailureError(
            f"only failed runs can be {action}; the verdict is {observed.verdict.value.upper()}"
            + (f" ({observed.error})" if observed.error else "")
        )
    return original, summarise(observed.result.metadata.run_id, observed)


def _input_error(exc: Exception, args: argparse.Namespace) -> int:
    """Print why a command that works on a failed run stopped, and return the exit code."""
    if isinstance(exc, FileNotFoundError):
        text = f"file not found: {exc.filename}"
    elif isinstance(exc, ValidationError):
        text = f"invalid input:\n{exc}"
    elif isinstance(exc, KeyError):
        text = f"{args.store} holds no run {exc}"
    else:
        text = str(exc)
    print(f"error: {text}", file=sys.stderr)
    return (
        EXIT_SIMULATION_FAILED
        if isinstance(exc, InterventionIsolationError)
        else EXIT_INVALID_INPUT
    )


def _investigate(args: argparse.Namespace) -> int:
    if not _names_one_source(args):
        return EXIT_INVALID_INPUT
    started = time.perf_counter()
    try:
        config = _investigation_config(args)
        setup, original = _failed_run_source(args)
        with HighwayEnvBackend() as backend:
            original, summary = _observed_failure(setup, original, backend, "investigated")
            root = args.output / investigation_id(summary, config)
            stored = None
            if not args.rerun and (root / "public" / RESULT_FILE).is_file():
                stored = load_investigation(root)
            if stored is not None and stored[1].setup == setup:
                result, hidden = stored
            else:
                outcome, observed, hidden = run_investigation(
                    setup, backend, config, original=original
                )
                save_investigation(args.output, outcome, observed, hidden)
                result, stored = outcome.result, None
    except (OSError, ValueError, KeyError, InterventionIsolationError) as exc:
        if isinstance(exc, OSError) and not isinstance(exc, FileNotFoundError):
            raise
        return _input_error(exc, args)
    lines = [
        f"investigation : {result.investigation_id}"
        + ("" if stored is None else " (stored result; --rerun simulates again)"),
        f"original run  : {result.original.run_id}, violated "
        f"{', '.join(result.original.violated_requirement_ids)}",
        f"scenario hash : {result.original.scenario_hash}",
        f"seed          : {result.original.seed}",
        f"reproduced    : {'yes, bit for bit' if result.reproduced else 'NO'}",
        f"strategy      : {result.config.strategy.value}, {result.simulations_used} of at most "
        f"{result.config.max_simulations} simulations, {result.termination.value}",
        "",
        "findings:",
    ]
    lines.extend(
        f"  {number:3} {subject:42} {status:14} {why}"
        for number, subject, status, why in finding_rows(result)
    )
    lines += ["", f"conclusion    : {conclusion_text(result)}"]
    lines.extend(f"open          : {note}" for note in result.ambiguities)
    lines += [
        "",
        "true safety metrics (operator only; not seen by the investigation):",
        safety_comparison(result, hidden),
        "",
        "note          : supported means contributing in this scenario, not a sole root cause",
        f"public report : {root / 'public' / REPORT_FILE}",
        f"ground truth  : {root / 'ground_truth' / OPERATOR_REPORT_FILE}",
        f"wall time     : {time.perf_counter() - started:.2f} s",
    ]
    print("\n".join(lines))
    return EXIT_OK


def _minimize(args: argparse.Namespace) -> int:
    if not _names_one_source(args):
        return EXIT_INVALID_INPUT
    started = time.perf_counter()
    try:
        config = MinimizationConfig(
            max_simulations=args.budget,
            timing_tolerance_s=args.timing_tolerance,
            simplify_numbers=args.numbers,
            max_numeric_simulations=args.numbers_budget,
        )
        if args.system is not None and args.store is not None:
            raise ValueError("--system applies to a scenario file, not to a stored run")
        setup, original = _failed_run_source(args)
        if args.system is not None:
            system = load_json(args.system, SystemVersion)
            setup = setup.model_copy(update={"system": system})
        with HighwayEnvBackend() as backend:
            original, summary = _observed_failure(setup, original, backend, "minimized")
            root = args.output / minimization_id(summary, config)
            stored = None
            if not args.rerun and (root / "public" / MINIMIZATION_FILE).is_file():
                stored = load_minimization(root)
            if stored is not None and stored[1].setup == setup:
                result = stored[0]
            else:
                outcome, observed, hidden = run_minimization(
                    setup, backend, config, original=original
                )
                save_minimization(args.output, outcome, observed, hidden)
                result, stored = outcome.result, None
        if args.export is not None:
            export_scenario(result.minimized_scenario, args.export)
    except (OSError, ValueError, KeyError, InterventionIsolationError) as exc:
        if isinstance(exc, OSError) and not isinstance(exc, FileNotFoundError):
            raise
        return _input_error(exc, args)
    criterion = result.criterion
    lines = [
        f"minimization  : {result.minimization_id}"
        + ("" if stored is None else " (stored result; --rerun simulates again)"),
        f"original run  : {result.original.run_id}, scenario hash {result.original.scenario_hash}",
        f"reproduced    : {'yes, bit for bit' if result.reproduced else 'NO'}",
        f"to preserve   : {criterion.failure_mode.value} with "
        f"{criterion.affected_actor_id or 'no other vehicle'}, violated "
        f"{', '.join(criterion.violated_requirement_ids)}",
        "",
        f"{'':24}{'before':>8}{'after':>8}",
        *(f"{label:24}{old:>8}{new:>8}" for label, old, new in size_rows(result)),
        "",
        f"reduction     : {reduction_percent(result):.0f} % of the complexity",
        f"experiments   : {experiment_text(result)}",
        f"failure kept  : {'yes' if failure_preserved(result) else 'not tested'}"
        f" (run {result.minimized_run.run_id})",
        f"still there   : {', '.join(result.remaining_elements) or 'only protected elements'}",
        f"status        : {result.status.value}. {STATUS_TEXT[result.status]}",
        f"scenario      : {args.export or root / 'public' / SCENARIO_FILE}",
        f"public report : {root / 'public' / MINIMIZATION_REPORT_FILE}",
        f"wall time     : {time.perf_counter() - started:.2f} s",
    ]
    print("\n".join(lines))
    return EXIT_OK if result.reproduced else EXIT_SIMULATION_FAILED


def _export_case(args: argparse.Namespace) -> int:
    try:
        system = None if args.system is None else load_json(args.system, SystemVersion)
        with HighwayEnvBackend() as backend:
            if args.minimization is not None:
                case = export_minimization(
                    args.minimization,
                    args.name,
                    backend,
                    system=system,
                    description=args.description,
                )
            else:
                if system is None:
                    raise ValueError("--nominal needs --system")
                scenario = load_scenario(args.nominal)
                run_id = "nominal-" + scenario.scenario_hash()[:12]
                observed = BackendSystemRunner(backend).run(system, scenario, run_id=run_id)
                case = nominal_case(
                    args.name, scenario, observed, system, description=args.description
                )
        path = save_case(case, args.output)
    except (FileNotFoundError, FileExistsError, ValueError) as exc:
        if isinstance(exc, FileExistsError):
            print(f"error: {exc}", file=sys.stderr)
            return EXIT_INVALID_INPUT
        return _input_error(exc, args)
    print(f"{case.kind.value} case written to {path}; review it and commit it")
    return EXIT_OK


def _run_regression(args: argparse.Namespace) -> int:
    started = time.perf_counter()
    try:
        cases = load_cases(args.cases)
        candidate = load_json(args.candidate, SystemVersion)
        baseline = None if args.baseline is None else load_json(args.baseline, SystemVersion)
    except (FileNotFoundError, ValueError) as exc:
        return _input_error(exc, args)
    with HighwayEnvBackend() as backend:
        outcome = run_suite(
            cases,
            candidate,
            BackendSystemRunner(backend),
            created_at_utc=datetime.now(UTC),
            baseline=baseline,
        )
    root = save_suite(args.output, outcome)
    report = outcome.report
    print(f"regression    : {report.report_id}, candidate {candidate.name}")
    for name, before, after, result, accepted in comparison_rows(report):
        print(f"\n{name}: {result} (satisfied: {accepted})\n  {before}\n  {after}")
    for comparison in report.comparisons:
        for problem in comparison.problems:
            print(f"  problem in {comparison.case_name}: {problem}")
    print()
    print("\n".join(summary_lines(report)))
    print(f"\nnote          : {SCOPE_NOTE}")
    print(f"results       : {root / 'public' / REGRESSION_FILE}")
    print(f"wall time     : {time.perf_counter() - started:.2f} s")
    if any(c.outcome is RegressionOutcome.INVALID_COMPARISON for c in report.comparisons):
        return EXIT_SIMULATION_FAILED
    return EXIT_OK if report.accepted else EXIT_NOT_SATISFIED


def _agent_policy(args: argparse.Namespace) -> AgentPolicy:
    if args.mode == PolicyKind.DETERMINISTIC.value:
        return DeterministicPolicy()
    return LlmPolicy(OpenRouterModel(llm_settings(os.environ, model=args.model)))


def _approver(answer: str) -> Callable[[ApprovalRequest], bool]:
    """Return who approves expensive experiments. Without a terminal nobody does."""

    def approve(request: ApprovalRequest) -> bool:
        if answer != "ask":
            return answer == "always"
        text = (
            f"approval needed: {request.call.tool.value}, {request.reason}. "
            f"{request.remaining_simulations} simulations are left in the budget."
        )
        if not sys.stdin.isatty():
            print(f"{text} Denied: there is no terminal to ask on (see --approve).")
            return False
        return input(f"{text} Run it? [y/N] ").strip().lower() in ("y", "yes")

    return approve


def _agent_ask(args: argparse.Namespace) -> int:
    started = time.perf_counter()
    now = datetime.now(UTC)
    try:
        if not (args.store / "public").is_dir():
            raise ValueError(f"no experiment store at {args.store}")
        config = agent_config(os.environ, max_simulations=args.budget)
        policy = _agent_policy(args)
        with HighwayEnvBackend() as backend:
            simulators = HiddenStoreSimulators(args.store, backend)
            toolbox = Toolbox(
                args.store,
                simulators,
                config,
                regression_dir=args.regression_dir,
                created_at_utc=now,
            )
            workflow = InvestigationWorkflow(toolbox, policy, _approver(args.approve))
            record = workflow.run(args.request, created_at_utc=now)
        root = save_agent_investigation(args.output, record, toolbox, simulators)
    except ValueError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return EXIT_INVALID_INPUT
    print(render_agent_report(record))
    print(f"record        : {root / 'public' / AGENT_RECORD_FILE}")
    print(f"wall time     : {time.perf_counter() - started:.2f} s")
    return EXIT_OK


def _agent_evaluate(args: argparse.Namespace) -> int:
    now = datetime.now(UTC)
    try:
        questions = load_questions(args.questions)
        base = agent_config({})  # the environment must not change what is measured
        store = Path(questions.store)
        if not (store / "public").is_dir():
            raise ValueError(f"no experiment store at {store}")
        policies = [_agent_policy(args) for _ in questions.questions]
    except (FileNotFoundError, ValueError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return EXIT_INVALID_INPUT
    with HighwayEnvBackend() as backend:
        scores = [
            evaluate_question(
                question, policy, store, backend, base, args.regression_dir, created_at_utc=now
            )
            for question, policy in zip(questions.questions, policies, strict=True)
        ]
    command = (
        f"uv run autotrace-ai agent evaluate --questions {args.questions.as_posix()} "
        f"--mode {args.mode}"
    )
    policy_name = args.mode
    usage = [s.record.usage for s in scores if s.record.usage is not None]
    if usage:
        policy_name += f" ({usage[0].model}, {sum(u.calls for u in usage)} calls)"
    text = render_evaluation(questions.name, policy_name, scores, command=command)
    if args.report is not None:
        args.report.parent.mkdir(parents=True, exist_ok=True)
        args.report.write_text(text, encoding="utf-8", newline="\n")
    print(text)
    return EXIT_OK if all(score.passed for score in scores) else EXIT_NOT_SATISFIED


def _dataset_name(args: argparse.Namespace) -> str | None:
    """Return the dataset a command refers to, or print an error and return ``None``."""
    if not args.store.is_dir():
        print(f"error: no experiment store at {args.store}", file=sys.stderr)
        return None
    with PublicStore(args.store, read_only=True) as public:
        names = public.dataset_names()
    if args.dataset is None and len(names) == 1:
        return names[0]
    if args.dataset in names:
        return str(args.dataset)
    problem = "choose one with --dataset" if args.dataset is None else f"no {args.dataset!r}"
    print(f"error: {problem}; {args.store} holds: {', '.join(names)}", file=sys.stderr)
    return None


def _train_diagnosis(args: argparse.Namespace, name: str) -> int:
    table, manifest = restricted_feature_table(args.store, name)
    result = train_diagnosis_model(args.store, name, table, manifest.spec_hash)
    path = write_json(model_path(args.store, name), result.model)
    counts = ", ".join(f"{m.value} {count}" for m, count in result.class_counts.items())
    print(f"trained on       : {result.model.training_run_count} development failures ({counts})")
    for penalty, score in result.balanced_accuracy.items():
        chosen = "  <- selected" if penalty == result.model.regularisation else ""
        print(f"cross-validation : C={penalty:g}, balanced accuracy {score:.3f}{chosen}")
    print(f"model            : {path}")
    return EXIT_OK


def _diagnose(args: argparse.Namespace, name: str) -> int:
    path = model_path(args.store, name)
    if not path.is_file():
        raise ValueError(f"no trained model for {name}; run `train-diagnosis` first")
    model = load_json(path, DiagnosisModel)
    table, manifest = restricted_feature_table(args.store, name)
    results = []
    if args.method in ("both", DiagnosisMethod.SUPERVISED.value):
        results.append(diagnose_supervised(args.store, name, table, manifest.spec_hash, model))
    if args.method in ("both", DiagnosisMethod.LABEL_FREE.value):
        results.append(diagnose_label_free(args.store, name, table))
    for diagnoses in results:
        stored = write_json(diagnoses_path(args.store, name, diagnoses.method), diagnoses)
        count = len(diagnoses.diagnoses)
        print(f"{diagnoses.method.value:17}: {count} failed runs diagnosed, {stored}")
        if args.run is None:
            continue
        found = next((d for d in diagnoses.diagnoses if d.run_id == args.run), None)
        if found is None:
            raise ValueError(f"{args.run} is not a failed run of {name}")
        for item in found.hypotheses:
            print(f"  {item.rank}. {item.mechanism.value:23} {item.score:.3f}  {item.status}")
    return EXIT_OK


def _score_diagnosis(args: argparse.Namespace, name: str) -> int:
    rankings = {}
    source_hashes = {}
    for diagnosis_method in DiagnosisMethod:
        path = diagnoses_path(args.store, name, diagnosis_method)
        if not path.is_file():
            raise ValueError(f"no stored diagnoses for {name}; run `diagnose` first")
        diagnoses = load_json(path, DiagnosisSet)
        rankings[diagnosis_method.value] = rankings_of(diagnoses)
        source_hashes[diagnosis_method.value] = diagnoses.source_hash
    rankings[SCENARIO_BASELINE] = scenario_type_rankings(args.store, name)
    results = {
        partition.value: {
            label: score_method(args.store, name, partition, ranking)
            for label, ranking in rankings.items()
        }
        for partition in (PartitionName.VALIDATION, PartitionName.EVALUATION)
    }
    with GroundTruthStore(args.store, read_only=True) as private:
        config = private.dataset_config(name)
    if config is None:
        raise ValueError(f"the store holds no recipe of {name}")
    write_scores(args.store, name, results)
    steps = ("train-diagnosis", "diagnose", "score-diagnosis")
    report = render_diagnosis_report(
        results,
        dataset=name,
        commands=[f"uv run autotrace-ai {step} --dataset {name}" for step in steps],
        source_hashes=source_hashes,
        dataset_seed=config.seed,
        dataset_config_hash=model_hash(config),
    )
    args.report.parent.mkdir(parents=True, exist_ok=True)
    args.report.write_text(report, encoding="utf-8")
    for label, scopes in results[PartitionName.EVALUATION.value].items():
        scores = scopes["all failures"]
        print(
            f"{label:18}: first hypothesis correct in {scores.top1:.1%} of "
            f"{scores.run_count} held-out failures"
        )
    print(f"report            : {args.report}")
    return EXIT_OK


_DIAGNOSIS_COMMANDS = {
    "train-diagnosis": _train_diagnosis,
    "diagnose": _diagnose,
    "score-diagnosis": _score_diagnosis,
}


def _diagnosis_command(args: argparse.Namespace) -> int:
    name = _dataset_name(args)
    if name is None:
        return EXIT_INVALID_INPUT
    try:
        return _DIAGNOSIS_COMMANDS[args.command](args, name)
    except (ValueError, FileNotFoundError) as error:
        print(f"error: {error}", file=sys.stderr)
        return EXIT_INVALID_INPUT


def _strategy_benchmark(args: argparse.Namespace) -> int:
    name = _dataset_name(args)
    if name is None:
        return EXIT_INVALID_INPUT

    def progress(done: int, total: int) -> None:
        if done % 50 == 0 or done == total:
            print(f"  {done} of {total} runs", flush=True)

    try:
        if args.workers < 1:
            raise ValueError("--workers must be at least 1")
        path = model_path(args.store, name)
        if not path.is_file():
            raise ValueError(f"no trained model for {name}; run `train-diagnosis` first")
        model = load_json(path, DiagnosisModel)
        recipe = load_json(args.test_recipe, DatasetConfig)
        print("development failures")
        training = development_cases(
            args.store, name, args.output, workers=args.workers, progress=progress
        )
        if model.feature_spec_hash != training.key["feature_spec_hash"]:
            raise ValueError("the diagnosis model uses other features; run `train-diagnosis`")
        development = develop(training.cases)
        for strategy, own in development.results.items():
            print(f"  {strategy:15}: {mean_tests(own, training.cases):.2f} mean tests")
        print(f"  reference rule : {development.reference}")
        if args.development_only:
            return EXIT_OK
        with PublicStore(args.store, read_only=True) as public:
            used = [
                str(public.run_row(r)["scenario_hash"]) for r, _, _ in public.dataset_runs(name)
            ]
        print("fresh test runs")
        test = fresh_cases(
            recipe,
            model_hash(recipe),
            args.output,
            used_scenarios=used,
            workers=args.workers,
            progress=progress,
        )
    except (ValueError, FileNotFoundError) as error:
        print(f"error: {error}", file=sys.stderr)
        return EXIT_INVALID_INPUT
    benchmark = run_benchmark(training, test, model)
    commands = [
        f"uv run autotrace-ai train-diagnosis --dataset {name}",
        f"uv run autotrace-ai strategy-benchmark --dataset {name}",
    ]
    args.report.parent.mkdir(parents=True, exist_ok=True)
    args.report.write_text(
        render_strategy_report(benchmark, commands=commands), encoding="utf-8", newline="\n"
    )
    for strategy, own in benchmark.results.items():
        print(f"  {strategy:15}: {mean_tests(own, test.cases):.2f} mean tests")
    print(f"report: {args.report}")
    return EXIT_OK


def _dashboard(args: argparse.Namespace) -> int:
    app = Path(__file__).parent / "faults" / "dashboard_app.py"
    command = [sys.executable, "-m", "streamlit", "run", str(app)]
    command += [f"--server.port={args.port}", f"--server.address={args.address}"]
    if args.address in {"0.0.0.0", "::"}:
        # Without it Streamlit asks an outside service for the public address of this machine.
        command.append("--browser.serverAddress=localhost")
    if args.no_browser:
        command.append("--server.headless=true")
    try:
        return subprocess.run(command, check=False).returncode
    except KeyboardInterrupt:
        return EXIT_OK


def _quick_demo(args: argparse.Namespace) -> int:
    from autotrace_ai.faults.quick_demo import run_quick_demo

    try:
        return EXIT_OK if run_quick_demo(args.output, main) else EXIT_NOT_SATISFIED
    except ValueError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return EXIT_INVALID_INPUT


def _release_benchmark(args: argparse.Namespace) -> int:
    from autotrace_ai.benchmarks.release import SECTIONS, ReleaseSettings, run_sections
    from autotrace_ai.benchmarks.release_report import render_report

    names = args.only or list(SECTIONS)
    try:
        if unknown := sorted(set(names) - set(SECTIONS)):
            raise ValueError(f"unknown sections {unknown}; choose from {', '.join(SECTIONS)}")
        if args.workers < 1:
            raise ValueError("--workers must be at least 1")
        settings = ReleaseSettings(
            root=Path(),
            store=args.store,
            output=args.output,
            training_recipe=args.training_recipe,
            test_recipe=args.test_recipe,
            workers=args.workers,
        )
        results = run_sections(settings, names, rerun=args.rerun)
    except (ValueError, FileNotFoundError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return EXIT_INVALID_INPUT
    args.report.parent.mkdir(parents=True, exist_ok=True)
    args.report.write_text(
        render_report(results, command="uv run autotrace-ai release-benchmark"),
        encoding="utf-8",
        newline="\n",
    )
    print(f"report       : {args.report}")
    return EXIT_OK


def main(argv: Sequence[str] | None = None) -> int:
    """Run the command line and return the exit code."""
    args = _build_parser().parse_args(argv)
    if args.command == "simulate":
        return _simulate(args)
    if args.command == "quick-demo":
        return _quick_demo(args)
    if args.command == "release-benchmark":
        return _release_benchmark(args)
    if args.command == "compare":
        return _compare(args)
    if args.command == "evaluate":
        return _evaluate(args)
    if args.command == "generate-dataset":
        return _generate_dataset(args)
    if args.command == "dataset-summary":
        return _dataset_summary(args)
    if args.command == "extract-features":
        return _extract_features(args)
    if args.command == "cluster":
        return _cluster(args)
    if args.command == "autoencoder":
        return _autoencoder(args)
    if args.command == "investigate":
        return _investigate(args)
    if args.command == "minimize":
        return _minimize(args)
    if args.command == "regression":
        return _export_case(args) if args.action == "export" else _run_regression(args)
    if args.command == "agent":
        return _agent_ask(args) if args.action == "ask" else _agent_evaluate(args)
    if args.command == "dashboard":
        return _dashboard(args)
    if args.command == "strategy-benchmark":
        return _strategy_benchmark(args)
    if args.command in _DIAGNOSIS_COMMANDS:
        return _diagnosis_command(args)
    return EXIT_INVALID_INPUT  # pragma: no cover - argparse rejects unknown commands


if __name__ == "__main__":
    raise SystemExit(main())
