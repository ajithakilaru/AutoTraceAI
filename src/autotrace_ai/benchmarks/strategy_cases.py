"""Collect the evidence of the strategy benchmark: one exhaustive investigation per failure.

Every failure is investigated once by the real engine with all single repairs, the run with
every component nominal and, where the engine asks for them, the paired repairs. A strategy
only changes the order of these deterministic runs, so every order can afterwards be
evaluated on the same evidence without simulating again.

Development cases are the stored development failures of a dataset. Test cases are fresh:
the recipe gives new scenarios, and each one is run without a fault, with each of two
faults, and with both faults at once.
"""

import json
from collections.abc import Callable, Iterable, Sequence
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Final

import numpy as np
import pandas as pd

from autotrace_ai import __version__
from autotrace_ai.datasets.plan import build_plan
from autotrace_ai.faults.counterfactual import observe_original, run_investigation, stored_run
from autotrace_ai.faults.injector import FAULT_COMPONENT
from autotrace_ai.ground_truth.dataset import DatasetConfig
from autotrace_ai.ground_truth.faults import FaultType
from autotrace_ai.ground_truth.investigation import HiddenSetup
from autotrace_ai.ml.events import anchor_event
from autotrace_ai.ml.features import FeatureConfig, FeatureSet, restricted_features
from autotrace_ai.ml.pipeline import run_ids_hash, spec_hash
from autotrace_ai.ml.signals import signals_from_result
from autotrace_ai.schemas.dataset import FindingStatus, PartitionName
from autotrace_ai.schemas.diagnosis import Mechanism
from autotrace_ai.schemas.investigation import (
    HypothesisKind,
    InvestigationConfig,
    InvestigationTermination,
)
from autotrace_ai.schemas.safety import Verdict
from autotrace_ai.simulation.highway_env_backend import HighwayEnvBackend
from autotrace_ai.storage.public import PublicStore

EXHAUSTIVE: Final = InvestigationConfig(test_pairs=True)
Pair = tuple[Mechanism, Mechanism]


@dataclass(frozen=True)
class StrategyCase:
    """One failure with the results of every test.

    Attributes:
        case_id: Identifier of the failed run.
        base_scenario_id: Group for folds and intervals.
        scenario_type: Public scenario type.
        fault_count: Injected faults. Hidden; used to report subsets only.
        features: Restricted features of the failed run; ``None`` if missing.
        suspicion: Rule-based suspicion of each test, from the engine's hypotheses.
        useful: Tests with a supported finding. ``no_component`` stands for the run with
            every component nominal.
        useful_pairs: Paired repairs with a supported finding.
        simulations: Simulations made for this case, the reproduction included.
    """

    case_id: str
    base_scenario_id: str
    scenario_type: str
    fault_count: int
    features: dict[str, float | None]
    suspicion: dict[Mechanism, float]
    useful: tuple[Mechanism, ...]
    useful_pairs: tuple[Pair, ...]
    simulations: int


@dataclass(frozen=True)
class CaseSet:
    """Collected cases and what they cost.

    Attributes:
        key: Identifies the recipe, the software and the feature definitions.
        original_runs: Runs simulated to find the failures.
        cases: One entry per failure.
    """

    key: dict[str, str]
    original_runs: int
    cases: tuple[StrategyCase, ...]

    @property
    def investigation_runs(self) -> int:
        """Simulations of all investigations together."""
        return sum(case.simulations for case in self.cases)


@dataclass(frozen=True)
class _Job:
    case_id: str
    base_scenario_id: str
    setup: HiddenSetup


_backend: HighwayEnvBackend | None = None


def investigate_case(job: _Job) -> StrategyCase | None:
    """Investigate one run exhaustively, or return ``None`` if it did not fail.

    Raises:
        RuntimeError: If the investigation did not reach the end. A partial result would
            favour some strategies.
    """
    global _backend  # one simulator per worker process
    if _backend is None:
        _backend = HighwayEnvBackend()
    original = observe_original(job.setup, _backend, run_id=job.case_id)
    if original[0].verdict is Verdict.INVALID:
        raise RuntimeError(f"{job.case_id} could not be judged: {original[0].error}")
    if original[0].verdict is not Verdict.FAIL:
        return None
    outcome, observed, _ = run_investigation(job.setup, _backend, EXHAUSTIVE, original=original)
    result = outcome.result
    if result.termination is not InvestigationTermination.ALL_TESTED:
        raise RuntimeError(f"{job.case_id}: investigation ended with {result.termination.value}")
    assert observed.result is not None  # a judged failure has telemetry
    scenario = job.setup.scenario
    values = restricted_features(
        signals_from_result(observed.result),
        anchor_event(scenario),
        scenario.simulation.control_period_s,
        FeatureConfig(),
    )
    suspicion: dict[Mechanism, float] = {}
    useful: list[Mechanism] = []
    useful_pairs: list[Pair] = []
    for hypothesis, finding in zip(result.hypotheses, result.findings, strict=True):
        supported = finding.status is FindingStatus.SUPPORTED_CONTRIBUTING_FACTOR
        if hypothesis.kind is HypothesisKind.COMPONENT_PAIR:
            if supported:
                first, second = (Mechanism(c.value) for c in hypothesis.components)
                useful_pairs.append((first, second))
            continue
        mechanism = (
            Mechanism(hypothesis.components[0].value)
            if hypothesis.components
            else Mechanism.NO_COMPONENT
        )
        suspicion[mechanism] = hypothesis.suspicion
        if supported:
            useful.append(mechanism)
    return StrategyCase(
        case_id=job.case_id,
        base_scenario_id=job.base_scenario_id,
        scenario_type=scenario.scenario_type.value,
        fault_count=sum(FAULT_COMPONENT[f.fault_type] is not None for f in job.setup.faults),
        features={n: float(v) if np.isfinite(v) else None for n, v in sorted(values.items())},
        suspicion=suspicion,
        useful=tuple(sorted(useful)),
        useful_pairs=tuple(sorted(useful_pairs)),
        simulations=result.simulations_used,
    )


def _development_jobs(store: Path, dataset: str) -> tuple[int, Iterable[_Job], int]:
    with PublicStore(store, read_only=True) as public:
        runs = [
            (run_id, base, str(public.run_row(run_id)["verdict"]))
            for run_id, base, part in public.dataset_runs(dataset)
            if part is PartitionName.DEVELOPMENT
        ]
    failed = [(r, base) for r, base, verdict in runs if Verdict(verdict) is Verdict.FAIL]

    def jobs() -> Iterable[_Job]:
        for run_id, base in failed:
            yield _Job(run_id, base, stored_run(store, run_id)[0])

    return len(runs), jobs(), len(failed)


def fresh_jobs(config: DatasetConfig) -> list[_Job]:
    """Return the runs of the fresh test set: per variant no fault, each fault, and both.

    Raises:
        ValueError: If the recipe does not draw two faults per variant.
    """
    if config.faults.faults_per_variant != 2:
        raise ValueError("the test recipe must draw two faults per variant")
    plan = build_plan(config)
    faults: dict[str, list[Any]] = {}
    for entry in plan.entries:
        if entry.fault.fault_type is not FaultType.NOMINAL:
            faults.setdefault(entry.scenario_hash, []).append(entry.fault)
    jobs = []
    for variant in plan.variants:
        scenario = variant.scenario
        drawn = faults[scenario.scenario_hash()]
        nominal = next(e.fault for e in plan.entries if e.fault.fault_type is FaultType.NOMINAL)
        for index, chosen in enumerate(((nominal,), *((f,) for f in drawn), tuple(drawn))):
            setup = HiddenSetup(
                scenario=scenario,
                faults=chosen,
                requirement_set=config.requirement_set,
                oracle=config.oracle,
            )
            case_id = f"t-{scenario.scenario_hash()[:16]}-{index}"
            jobs.append(_Job(case_id, variant.base.base_scenario_id, setup))
    return jobs


def _run(jobs: Iterable[_Job], workers: int, progress: Callable[[int], None]) -> list[StrategyCase]:
    cases: list[StrategyCase] = []

    def collect(results: Iterable[StrategyCase | None]) -> None:
        for number, case in enumerate(results, start=1):
            if case is not None:
                cases.append(case)
            progress(number)

    if workers == 1:
        collect(map(investigate_case, jobs))
    else:
        with ProcessPoolExecutor(max_workers=workers) as pool:
            collect(pool.map(investigate_case, jobs, chunksize=4))
    return cases


def _key(source: str) -> dict[str, str]:
    return {
        "source": source,
        "package_version": __version__,
        "feature_spec_hash": spec_hash(FeatureSet.RESTRICTED, FeatureConfig()),
    }


def _load(path: Path, key: dict[str, str]) -> CaseSet | None:
    if not path.is_file():
        return None
    data = json.loads(path.read_text(encoding="utf-8"))
    if data["key"] != key:
        return None
    return CaseSet(
        key=data["key"],
        original_runs=data["original_runs"],
        cases=tuple(
            StrategyCase(
                **{
                    **case,
                    "suspicion": {Mechanism(m): v for m, v in case["suspicion"].items()},
                    "useful": tuple(Mechanism(m) for m in case["useful"]),
                    "useful_pairs": tuple(
                        (Mechanism(a), Mechanism(b)) for a, b in case["useful_pairs"]
                    ),
                }
            )
            for case in data["cases"]
        ),
    )


def _save(path: Path, cases: CaseSet) -> CaseSet:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + ".tmp")
    temporary.write_text(json.dumps(asdict(cases), indent=1) + "\n", encoding="utf-8")
    temporary.replace(path)
    return cases


def development_cases(
    store: Path,
    dataset: str,
    output: Path,
    *,
    workers: int = 1,
    progress: Callable[[int, int], None] = lambda done, total: None,
) -> CaseSet:
    """Investigate every stored development failure, or load the stored cases.

    The store is opened read-only. Runs of other partitions are not touched. The failures
    are simulated again: the engine needs an original that repeats bit for bit, and a store
    may come from an earlier package version (see the reproducibility section of
    ``docs/limitations.md``).

    Raises:
        RuntimeError: If a stored failure no longer fails.
    """
    with PublicStore(store, read_only=True) as public:
        runs = sorted(run_id for run_id, _, _ in public.dataset_runs(dataset))
    source = f"{dataset}:{run_ids_hash(runs)}"
    path, key = output / "development_cases.json", _key(source)
    if (known := _load(path, key)) is not None:
        return known
    original_runs, jobs, total = _development_jobs(store, dataset)
    cases = _run(jobs, workers, lambda done: progress(done, total))
    if len(cases) != total:
        raise RuntimeError(f"{total - len(cases)} stored failures no longer fail")
    return _save(path, CaseSet(key, original_runs, tuple(cases)))


def fresh_cases(
    config: DatasetConfig,
    config_hash: str,
    output: Path,
    *,
    used_scenarios: Sequence[str] = (),
    workers: int = 1,
    progress: Callable[[int, int], None] = lambda done, total: None,
) -> CaseSet:
    """Simulate and investigate the fresh test set, or load the stored cases.

    Raises:
        ValueError: If a scenario was already used for training.
    """
    path, key = output / "test_cases.json", _key(f"{config.name}:{config_hash}")
    if (known := _load(path, key)) is not None:
        return known
    jobs = fresh_jobs(config)
    if {job.setup.scenario.scenario_hash() for job in jobs} & set(used_scenarios):
        raise ValueError("the test recipe repeats a scenario of the training dataset")
    cases = _run(jobs, workers, lambda done: progress(done, len(jobs)))
    return _save(path, CaseSet(key, len(jobs), tuple(cases)))


def feature_table(cases: Sequence[StrategyCase], partition: PartitionName) -> pd.DataFrame:
    """Return the public features of the cases, laid out like a stored feature table."""
    table = pd.DataFrame(
        [case.features for case in cases], index=[case.case_id for case in cases], dtype=float
    )
    table.insert(0, "base_scenario_id", [case.base_scenario_id for case in cases])
    table.insert(1, "scenario_type", [case.scenario_type for case in cases])
    table.insert(2, "partition", partition.value)
    return table
