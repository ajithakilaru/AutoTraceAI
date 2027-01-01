"""Release evaluation: every part of the project, measured on scenarios nobody has used before.

Models, settings and reference rules come from the development and validation runs of the
training dataset. The test dataset has its own recipe and seed and is only scored. Each
section writes one JSON file, so an interrupted evaluation continues and a report can say
which parts are missing. Results derive from fault labels: keep the output folder out of
reach of blind code.
"""

import json
import os
import platform
import sys
import time
from collections import Counter
from collections.abc import Callable, Iterable, Sequence
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict, dataclass
from datetime import UTC, datetime
from functools import partial
from importlib.metadata import version
from multiprocessing import get_context
from pathlib import Path
from typing import Any, Final

import numpy as np
import pandas as pd

from autotrace_ai import __version__
from autotrace_ai.agents.evaluation import QuestionScore, load_questions, summarise_scores
from autotrace_ai.agents.policy import DeterministicPolicy
from autotrace_ai.agents.settings import agent_config
from autotrace_ai.benchmarks.clustering import benchmark_clustering
from autotrace_ai.benchmarks.diagnosis import rankings_of, score_method
from autotrace_ai.benchmarks.strategies import (
    ML_DIAGNOSIS,
    ML_OUTCOME,
    RULE_GUIDED,
    STRATEGY_ORDER,
    develop,
    diagnosis_model_results,
    difference,
    interval,
    learned_results,
    mean_tests,
    rule_results,
)
from autotrace_ai.benchmarks.strategy_cases import (
    EXHAUSTIVE,
    development_cases,
    fresh_cases,
    fresh_jobs,
)
from autotrace_ai.datasets.plan import build_plan
from autotrace_ai.datasets.runner import generate_dataset
from autotrace_ai.diagnosis.ranking import diagnose_label_free, diagnose_supervised, model_scores
from autotrace_ai.faults.agent import evaluate_question
from autotrace_ai.faults.counterfactual import observe_original, run_investigation
from autotrace_ai.faults.minimization import run_minimization
from autotrace_ai.faults.regression import BackendSystemRunner, save_suite
from autotrace_ai.ground_truth.dataset import DatasetConfig
from autotrace_ai.ground_truth.faults import FaultConfig
from autotrace_ai.ground_truth.investigation import HiddenSetup
from autotrace_ai.hashing import model_hash, sha256_hex
from autotrace_ai.minimization.report import failure_preserved, reduction_percent
from autotrace_ai.ml.assisted import assisted_feature_table
from autotrace_ai.ml.clustering import cluster_dataset
from autotrace_ai.ml.pipeline import restricted_feature_table
from autotrace_ai.regression.cases import load_cases
from autotrace_ai.regression.runner import run_suite
from autotrace_ai.scenarios import background_traffic, with_background
from autotrace_ai.scenarios.feasibility import ScenarioFeasibilityError
from autotrace_ai.schemas.clustering import ClusteringFeatureSet, ClusteringMethod
from autotrace_ai.schemas.dataset import FindingStatus, PartitionName
from autotrace_ai.schemas.io import load_json, load_scenario
from autotrace_ai.schemas.minimization import MinimizationConfig
from autotrace_ai.schemas.safety import Verdict
from autotrace_ai.schemas.scenario import ScenarioConfig
from autotrace_ai.schemas.system import SystemVersion
from autotrace_ai.simulation.highway_env_backend import HighwayEnvBackend
from autotrace_ai.storage.public import PublicStore
from autotrace_ai.training.diagnosis import train_diagnosis_model

BUDGETS: Final = (2, 3, 4, 5)
"""Simulations per failure, the reproduction of the failed run included."""
MINIMIZATION_BUDGET: Final = 30
QUESTION_SETS: Final = ("evaluation_v1", "evaluation_paraphrases_v1")


@dataclass(frozen=True)
class ReleaseSettings:
    """What to evaluate and where.

    Attributes:
        root: Project folder with ``configs``, ``regression`` and ``datasets``.
        store: Experiment store. Missing datasets are generated in it; nothing is changed.
        output: Folder for the section results.
        training_recipe: Recipe of the dataset that models and settings come from.
        test_recipe: Recipe of the fresh dataset. It must hold evaluation runs only.
        workers: Processes for the investigations.
        minimizations_per_type: Failures minimized per scenario type.
        max_runs: Simulate at most this many runs per dataset, for a trial.
    """

    root: Path
    store: Path
    output: Path
    training_recipe: Path
    test_recipe: Path
    workers: int = 2
    minimizations_per_type: int = 12
    max_runs: int | None = None

    @property
    def training(self) -> DatasetConfig:
        """Return the training recipe."""
        return load_json(self.training_recipe, DatasetConfig)

    @property
    def test(self) -> DatasetConfig:
        """Return the test recipe."""
        return load_json(self.test_recipe, DatasetConfig)


# Determinism.


def _example_setups(root: Path) -> list[tuple[str, HiddenSetup]]:
    faults = sorted((root / "configs" / "faults").glob("*.json"))
    return [
        (
            f"{scenario.stem} / {fault.stem}",
            HiddenSetup(scenario=load_scenario(scenario), faults=(load_json(fault, FaultConfig),)),
        )
        for scenario in sorted((root / "configs" / "scenarios").glob("*.json"))
        for fault in faults
    ]


def _run_digest(setup: HiddenSetup) -> str:
    with HighwayEnvBackend() as backend:
        observed, evaluation = observe_original(setup, backend)
    data = observed.model_dump(mode="json")
    # The one field that says when a run was made, not what happened in it.
    del data["result"]["metadata"]["created_at_utc"]
    return sha256_hex(json.dumps(data, sort_keys=True) + evaluation.model_dump_json())


def determinism(settings: ReleaseSettings) -> dict[str, Any]:
    """Run every example scenario with every example fault in two separate processes."""
    names, setups = zip(*_example_setups(settings.root), strict=True)
    digests = []
    for _ in range(2):
        with ProcessPoolExecutor(1, mp_context=get_context("spawn")) as pool:
            digests.append(list(pool.map(_run_digest, setups, chunksize=len(setups))))
    different = [n for n, a, b in zip(names, *digests, strict=True) if a != b]
    return {
        "runs": len(names),
        "identical": len(names) - len(different),
        "different": different,
        "digest": sha256_hex("".join(digests[0])),
    }


# Data.


def _scenarios(config: DatasetConfig) -> set[str]:
    return {variant.scenario.scenario_hash() for variant in build_plan(config).variants}


def datasets(settings: ReleaseSettings) -> dict[str, Any]:
    """Generate missing datasets and check that training and test share no scenario."""
    training, test = settings.training, settings.test
    if test.development_percent or test.validation_percent:
        raise ValueError("the test recipe must hold evaluation runs only")
    for config in (training, test):
        generate_dataset(
            settings.store,
            config,
            HighwayEnvBackend,
            allow_large=True,
            max_runs=settings.max_runs,
        )
    result: dict[str, Any] = {}
    with PublicStore(settings.store, read_only=True) as store:
        for name in (training.name, test.name):
            rows = [(p, store.run_row(r)) for r, _, p in store.dataset_runs(name)]
            result["training" if name == training.name else "test"] = {
                "name": name,
                "runs": len(rows),
                "verdicts": dict(sorted(Counter(str(r["verdict"]) for _, r in rows).items())),
                "failures_per_type": dict(
                    sorted(
                        Counter(
                            str(r["scenario_type"]) for _, r in rows if r["verdict"] == "fail"
                        ).items()
                    )
                ),
                "package_versions": sorted({str(r["autotrace_version"]) for _, r in rows}),
            }
        groups: dict[str, set[PartitionName]] = {}
        for _, base, partition in store.dataset_runs(training.name):
            groups.setdefault(base, set()).add(partition)
    result["training"].update(seed=training.seed, config_hash=model_hash(training))
    result["test"].update(seed=test.seed, config_hash=model_hash(test))
    recipes = [
        load_json(path, DatasetConfig)
        for path in sorted((settings.root / "configs" / "datasets").glob("*.json"))
    ]
    fresh = _scenarios(test)
    result["shared_scenarios"] = {
        recipe.name: len(_scenarios(recipe) & fresh)
        for recipe in (training, *(r for r in recipes if r.name not in (training.name, test.name)))
    }
    result["training_groups"] = len(groups)
    result["groups_in_two_partitions"] = sum(len(parts) > 1 for parts in groups.values())
    if any(result["shared_scenarios"].values()):
        raise ValueError(f"test scenarios were used before: {result['shared_scenarios']}")
    return result


def _tables(settings: ReleaseSettings, assisted: bool = False) -> tuple[pd.DataFrame, str]:
    """Join the training dataset, without its evaluation part, and the test dataset."""
    build = assisted_feature_table if assisted else restricted_feature_table
    known, manifest = build(settings.store, settings.training.name)
    fresh, fresh_manifest = build(settings.store, settings.test.name)
    if manifest.spec_hash != fresh_manifest.spec_hash:
        raise ValueError("the two datasets have different feature specifications")
    known = known[known["partition"] != PartitionName.EVALUATION.value]
    return pd.concat([known, fresh]), manifest.spec_hash


# Learning.


def clustering(settings: ReleaseSettings) -> dict[str, Any]:
    """Cluster the fresh failures with settings selected on training data only."""
    results = []
    for features in ClusteringFeatureSet:
        table, _ = _tables(settings, features is ClusteringFeatureSet.ASSISTED)
        for method in ClusteringMethod:
            found = cluster_dataset(settings.store, settings.test.name, features, method, table)
            benchmark = benchmark_clustering(settings.store, settings.test.name, found)
            results.append(
                {
                    "features": features.value,
                    "method": method.value,
                    "parameters": found.metadata.selected_parameters,
                    **asdict(benchmark.scopes[0]),
                }
            )
    return {"results": results}


def diagnosis(settings: ReleaseSettings) -> dict[str, Any]:
    """Train on development labels, then diagnose and score the fresh failures."""
    known, manifest = restricted_feature_table(settings.store, settings.training.name)
    trained = train_diagnosis_model(
        settings.store, settings.training.name, known, manifest.spec_hash
    )
    table, spec = _tables(settings)
    name = settings.test.name
    fresh = table[table["partition"] == PartitionName.EVALUATION.value]
    methods = {
        "supervised": diagnose_supervised(settings.store, name, fresh, spec, trained.model),
        "label_free": diagnose_label_free(settings.store, name, table),
    }
    return {
        "training_failures": trained.model.training_run_count,
        "model_hash": model_hash(trained.model),
        "methods": {
            method: {
                scope: asdict(scores)
                for scope, scores in score_method(
                    settings.store, name, PartitionName.EVALUATION, rankings_of(found)
                ).items()
            }
            for method, found in methods.items()
        },
    }


def strategies(settings: ReleaseSettings) -> dict[str, Any]:
    """Compare test orders on the same failures with the same simulation budgets."""
    folder = settings.output / "strategy_cases"
    training = development_cases(
        settings.store, settings.training.name, folder, workers=settings.workers
    ).cases
    with PublicStore(settings.store, read_only=True) as store:
        used = [
            str(store.run_row(r)["scenario_hash"])
            for r, _, _ in store.dataset_runs(settings.training.name)
        ]
    test_set = fresh_cases(
        settings.test,
        model_hash(settings.test),
        folder,
        used_scenarios=used,
        workers=settings.workers,
    )
    cases = test_set.cases
    development = develop(training)
    known, manifest = restricted_feature_table(settings.store, settings.training.name)
    model = train_diagnosis_model(
        settings.store, settings.training.name, known, manifest.spec_hash
    ).model
    results = {
        **rule_results(cases, training),
        ML_DIAGNOSIS: diagnosis_model_results(cases, model),
        ML_OUTCOME: learned_results(training, cases, development.penalty),
    }
    rows = {}
    for name in STRATEGY_ORDER:
        own = results[name]
        within = {}
        for budget in BUDGETS:
            values = [own[c.case_id].explained_within[budget - 2] for c in cases]
            within[str(budget)] = [float(np.mean(values)), *interval(cases, values)]
        rows[name] = {
            "mean_tests": mean_tests(own, cases),
            "interval": interval(cases, [own[c.case_id].tests for c in cases]),
            "explained_within": within,
        }
    mean, (low, high) = difference(cases, results[ML_OUTCOME], results[development.reference])
    return {
        "runs": test_set.original_runs,
        "failures": len(cases),
        "reference": development.reference,
        "ml_outcome_minus_reference": [mean, low, high],
        "strategies": rows,
        "live": _live_check(settings, {c.case_id: c for c in cases}, results[RULE_GUIDED]),
    }


def _live_check(
    settings: ReleaseSettings, cases: dict[str, Any], expected: dict[str, Any]
) -> dict[str, Any]:
    """Run the real engine with each budget and compare it with the replayed result."""
    jobs = [job for job in fresh_jobs(settings.test) if job.case_id in cases]
    chosen = jobs[:: max(1, len(jobs) // 12)][:12]
    agreed = compared = over_budget = 0
    with HighwayEnvBackend() as backend:
        for job in chosen:
            for budget in BUDGETS:
                config = EXHAUSTIVE.model_copy(update={"max_simulations": budget})
                result = run_investigation(job.setup, backend, config)[0].result
                explained = any(
                    f.status is FindingStatus.SUPPORTED_CONTRIBUTING_FACTOR for f in result.findings
                )
                compared += 1
                over_budget += result.simulations_used > budget
                agreed += explained == bool(expected[job.case_id].explained_within[budget - 2])
    return {
        "failures": len(chosen),
        "compared": compared,
        "agreed": agreed,
        "over_budget": over_budget,
    }


# Minimization.


def _with_traffic(scenario: ScenarioConfig) -> ScenarioConfig:
    """Add two lanes of irrelevant-looking traffic, so that there is something to remove."""
    lanes = scenario.lane_count
    data = scenario.model_dump(mode="json")
    data["lane_count"] = lanes + 2
    return with_background(
        ScenarioConfig.model_validate(data),
        background_traffic(
            lanes=(lanes, lanes + 1),
            vehicles_per_lane=3,
            first_position_m=20.0,
            spacing_m=40.0,
            speed_mps=20.0,
            speed_spread_mps=3.0,
            seed=scenario.simulation.seed,
        ),
    )


def minimization(settings: ReleaseSettings) -> dict[str, Any]:
    """Minimize fresh failures and simulate every result again from its JSON text.

    At most one failure per base scenario is used, because variants resemble each other.
    """
    config = MinimizationConfig(max_simulations=MINIMIZATION_BUDGET)
    rows: list[dict[str, Any]] = []
    done: Counter[str] = Counter()
    seen: set[str] = set()
    with HighwayEnvBackend() as backend:
        for job in fresh_jobs(settings.test):
            kind = job.setup.scenario.scenario_type.value
            if job.base_scenario_id in seen or done[kind] >= settings.minimizations_per_type:
                continue
            try:
                scenario = _with_traffic(job.setup.scenario)
            except ScenarioFeasibilityError:
                continue
            setup = job.setup.model_copy(update={"scenario": scenario})
            original = observe_original(setup, backend)
            if original[0].verdict is not Verdict.FAIL:
                continue
            done[kind] += 1
            seen.add(job.base_scenario_id)
            result = run_minimization(setup, backend, config, original=original)[0].result
            again = ScenarioConfig.model_validate_json(result.minimized_scenario.model_dump_json())
            with HighwayEnvBackend() as other:
                repeated = observe_original(setup.model_copy(update={"scenario": again}), other)[0]
            rows.append(
                {
                    "case": job.case_id,
                    "scenario_type": kind,
                    "status": result.status.value,
                    "before": result.original_complexity.total,
                    "after": result.minimized_complexity.total,
                    "actors_before": len(scenario.actors),
                    "actors_after": len(again.actors),
                    "reduction_percent": reduction_percent(result),
                    "simulations": result.simulations_used,
                    "claimed_preserved": failure_preserved(result),
                    "independently_preserved": _same_failure(original[0], repeated),
                }
            )
    return {"budget": MINIMIZATION_BUDGET, "cases": rows}


def _same_failure(original: Any, repeated: Any) -> bool:
    """Compare two failures without the code of the minimizer."""
    if repeated.verdict is not Verdict.FAIL:
        return False
    a, b = original.signature, repeated.signature
    return (
        a.failure_mode is b.failure_mode
        and a.affected_actor_id == b.affected_actor_id
        and sorted(a.violated_requirement_ids) == sorted(b.violated_requirement_ids)
    )


# Agent.


def agent(settings: ReleaseSettings) -> dict[str, Any]:
    """Score the agent with fixed rules. Settings of the environment are ignored."""
    now = datetime.now(UTC)
    regression_dir = settings.output / "regression"
    candidate = load_json(settings.root / "configs" / "systems" / "acc_v1_2.json", SystemVersion)
    result: dict[str, Any] = {"question_sets": {}}
    with HighwayEnvBackend() as backend:
        suite = run_suite(
            load_cases(settings.root / "regression" / "cases"),
            candidate,
            BackendSystemRunner(backend),
            created_at_utc=now,
        )
        save_suite(regression_dir, suite)
        for name in QUESTION_SETS:
            questions = load_questions(settings.root / "configs" / "agent" / f"{name}.json")
            scores: list[QuestionScore] = [
                evaluate_question(
                    question,
                    DeterministicPolicy(),
                    settings.root / questions.store,
                    backend,
                    agent_config({}),
                    regression_dir,
                    created_at_utc=now,
                )
                for question in questions.questions
            ]
            result["question_sets"][name] = {
                **asdict(summarise_scores(scores)),
                "not_met": [s.question.question_id for s in scores if not s.passed],
            }
    result["regression"] = {
        "satisfied": sum(c.accepted for c in suite.report.comparisons),
        "cases": len(suite.report.comparisons),
        "outcomes": dict(Counter(c.outcome.value for c in suite.report.comparisons)),
    }
    return result


# Resources.


def peak_memory_mb() -> float:
    """Return the largest amount of physical memory this process has used."""
    if sys.platform == "win32":
        import ctypes
        from ctypes import wintypes

        class Counters(ctypes.Structure):
            _fields_ = [
                ("cb", wintypes.DWORD),
                ("PageFaultCount", wintypes.DWORD),
                *(
                    (name, ctypes.c_size_t)
                    for name in (
                        "PeakWorkingSetSize",
                        "WorkingSetSize",
                        "QuotaPeakPagedPoolUsage",
                        "QuotaPagedPoolUsage",
                        "QuotaPeakNonPagedPoolUsage",
                        "QuotaNonPagedPoolUsage",
                        "PagefileUsage",
                        "PeakPagefileUsage",
                    )
                ),
            ]

        counters = Counters()
        counters.cb = ctypes.sizeof(counters)
        process = ctypes.windll.kernel32.GetCurrentProcess
        process.restype = wintypes.HANDLE
        query = ctypes.windll.psapi.GetProcessMemoryInfo
        query.argtypes = [wintypes.HANDLE, ctypes.c_void_p, wintypes.DWORD]
        if not query(process(), ctypes.byref(counters), counters.cb):
            raise OSError("cannot read the memory use of this process")
        return float(counters.PeakWorkingSetSize) / 2**20
    import resource

    unit = 1 if sys.platform == "darwin" else 1024
    return float(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss) * unit / 2**20


def _timed(action: Callable[[], Any]) -> tuple[float, Any]:
    started = time.perf_counter()
    value = action()
    return time.perf_counter() - started, value


def _spread(values: Iterable[float]) -> dict[str, float]:
    low, middle, high = np.percentile(list(values), [5, 50, 95])
    return {"p5": float(low), "median": float(middle), "p95": float(high)}


def performance(settings: ReleaseSettings) -> dict[str, Any]:
    """Measure one process on one machine. Run it alone: other load changes the figures."""
    memory = {"start": peak_memory_mb()}
    setups = dict(_example_setups(settings.root))
    simulations, factors, investigations, reductions = [], [], [], []
    failures = []
    with HighwayEnvBackend() as backend:
        observe_original(next(iter(setups.values())), backend)  # loads the simulator
        for setup in setups.values():
            seconds, (observed, _) = _timed(partial(observe_original, setup, backend))
            simulations.append(seconds)
            factors.append(observed.result.samples[-1].time_s / seconds)
            if observed.verdict is Verdict.FAIL:
                failures.append((setup, (observed, _)))
        memory["after_simulations"] = peak_memory_mb()
        # Evenly over all scenarios: short and long failures differ tenfold.
        for setup, original in failures[:: max(1, len(failures) // 15)][:15]:
            seconds, outcome = _timed(
                partial(run_investigation, setup, backend, EXHAUSTIVE, original=original)
            )
            investigations.append((seconds, outcome[0].result.simulations_used))
            reductions.append(
                _timed(
                    partial(
                        run_minimization, setup, backend, MinimizationConfig(), original=original
                    )
                )[0]
            )
    name = settings.training.name
    extraction, (table, manifest) = _timed(
        lambda: restricted_feature_table(
            settings.store, settings.test.name, recompute=True, write=False
        )
    )
    known, _ = restricted_feature_table(settings.store, name)
    training, trained = _timed(
        lambda: train_diagnosis_model(settings.store, name, known, manifest.spec_hash)
    )
    inference, _ = _timed(lambda: [model_scores(table, trained.model) for _ in range(20)])
    memory["after_learning"] = peak_memory_mb()
    return {
        "hardware": {
            "processor": platform.processor() or platform.machine(),
            "logical_cpus": os.cpu_count(),
            "system": f"{platform.system()} {platform.release()}",
            "python": platform.python_version(),
        },
        "simulation_s": _spread(simulations),
        "simulated_seconds_per_second": _spread(factors),
        "simulations": len(simulations),
        "investigation_s": _spread(s for s, _ in investigations),
        "investigation_simulations": _spread(float(n) for _, n in investigations),
        "minimization_s": _spread(reductions),
        "failures_timed": len(investigations),
        "feature_extraction_ms_per_run": 1000 * extraction / len(table),
        "model_training_s": training,
        "model_inference_ms_per_run": 1000 * inference / 20 / len(table),
        "peak_memory_mb": memory,
    }


SECTIONS: Final[dict[str, Callable[[ReleaseSettings], dict[str, Any]]]] = {
    "determinism": determinism,
    "datasets": datasets,
    "clustering": clustering,
    "diagnosis": diagnosis,
    "strategies": strategies,
    "minimization": minimization,
    "agent": agent,
    "performance": performance,
}


def _key(settings: ReleaseSettings) -> dict[str, Any]:
    """Return what a stored section must agree with to be used again."""
    return {
        "package_version": __version__,
        "simulator_version": version("highway-env"),
        "training_recipe": model_hash(settings.training),
        "test_recipe": model_hash(settings.test),
        "minimizations_per_type": settings.minimizations_per_type,
        "max_runs": settings.max_runs,
    }


def run_sections(
    settings: ReleaseSettings,
    names: Sequence[str] = tuple(SECTIONS),
    *,
    rerun: bool = False,
    log: Callable[[str], None] = print,
) -> dict[str, dict[str, Any]]:
    """Run the named sections, or load stored ones, and return every section available."""
    settings.output.mkdir(parents=True, exist_ok=True)
    key = _key(settings)
    results = {}
    for name in SECTIONS:
        path = settings.output / f"{name}.json"
        stored = json.loads(path.read_text(encoding="utf-8")) if path.is_file() else None
        if stored is not None and stored["key"] != key:
            stored = None
        if name in names and (stored is None or rerun):
            log(f"{name:13}: running")
            seconds, value = _timed(partial(SECTIONS[name], settings))
            stored = {"key": key, "wall_time_s": seconds, "result": value}
            temporary = path.with_name(path.name + ".tmp")
            temporary.write_text(json.dumps(stored, indent=2) + "\n", encoding="utf-8")
            temporary.replace(path)
        elif stored is not None:
            log(f"{name:13}: stored result")
        if stored is not None:
            log(f"{name:13}: {stored['wall_time_s']:.1f} s")
            results[name] = stored
    return results
