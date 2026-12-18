"""Generating a dataset: register its plan, execute pending runs, resume after interruption.

:func:`generate_dataset` is incremental and idempotent:

* **Registration.** The first call registers the dataset, its plan and its pairs. A
  later call with the same name checks that the recipe is unchanged (same hash) and
  resumes; a different recipe under the same name is refused.
* **No duplicate simulations.** A plan never holds two runs with the same run key. A
  run key already stored by another dataset is not simulated again: the stored run is
  re-used and marked as such.
* **Resumable.** Runs execute one at a time in the plan's shuffled order. A run counts
  as done only when its last catalog transaction, which also marks its plan entry,
  has committed. Its files and public records are written before that, are complete
  files or rows on their own, and are simply overwritten if the run is executed
  again after an interruption.
* **Batches.** ``max_runs`` limits how many runs one call executes.

A simulator error is not hidden: the run is recorded with execution status
``simulation_failed``, verdict ``invalid`` and the error text, and its plan entry is
marked ``failed``. Failed runs are retried only on request.
"""

import time
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from datetime import UTC, datetime
from pathlib import Path
from typing import Final

from autotrace_ai import __version__
from autotrace_ai.datasets.plan import DatasetPlan, build_plan
from autotrace_ai.faults.experiment import run_experiment
from autotrace_ai.ground_truth.dataset import DatasetConfig, PlanStatus
from autotrace_ai.ground_truth.faults import ExperimentGroundTruth, ExperimentSpec
from autotrace_ai.hashing import model_hash
from autotrace_ai.interfaces.execution import SimulationBackend
from autotrace_ai.safety.evaluator import SafetyEvaluator, evaluate_run
from autotrace_ai.safety.signature import failure_signature
from autotrace_ai.schemas.dataset import (
    DatasetManifest,
    ExecutionStatus,
    PartitionContents,
    PartitionName,
)
from autotrace_ai.schemas.intervention import Intervention
from autotrace_ai.schemas.safety import SafetyRequirement, Verdict
from autotrace_ai.schemas.scenario import ScenarioConfig
from autotrace_ai.simulation.errors import SimulationError
from autotrace_ai.storage.private import GroundTruthStore, Pair, PlanEntry
from autotrace_ai.storage.public import SCENARIO_REQUIREMENTS, PublicRun, PublicStore
from autotrace_ai.telemetry.metadata import experiment_metadata, simulation_result

DEFAULT_MAX_PLANNED_RUNS = 500
"""Largest plan :func:`generate_dataset` accepts without ``allow_large``."""

PUBLIC_INTERVENTION: Final = Intervention()
"""Intervention recorded in the public catalog for every generated run.

A dataset's restoration runs are planned from ground truth: the component they restore
is the component of the injected fault. Publishing it would reveal the fault, so the
planned intervention is kept with the private label only.
"""


class DatasetConflictError(ValueError):
    """A dataset of this name exists with a different recipe."""


class PlanTooLargeError(ValueError):
    """The plan has more runs than allowed without explicit consent."""


@dataclass
class GenerationReport:
    """What one call of :func:`generate_dataset` did.

    Attributes:
        dataset: Dataset name.
        planned_runs: Distinct runs in the plan.
        resumed: Whether the dataset was already registered.
        reused_runs: Planned runs found in the store from earlier datasets.
        duplicates_removed: Plan entries dropped because their run key repeated.
        rejected_points: Rejected sampling candidates, per scenario type.
        executed: Runs simulated in this call.
        failed: Runs in this call whose simulation failed.
        pending: Runs still pending after this call.
        run_wall_times_s: Wall time of each run executed in this call.
        wall_time_s: Wall time of the whole call.
    """

    dataset: str
    planned_runs: int
    resumed: bool
    reused_runs: int = 0
    duplicates_removed: int = 0
    rejected_points: dict[str, int] = field(default_factory=dict)
    executed: int = 0
    failed: int = 0
    pending: int = 0
    run_wall_times_s: list[float] = field(default_factory=list)
    wall_time_s: float = 0.0


def _requirements(config: DatasetConfig, scenario: ScenarioConfig) -> tuple[SafetyRequirement, ...]:
    if config.requirement_set is None:
        return scenario.safety_requirements
    return config.requirement_set.requirements


def register(public: PublicStore, private: GroundTruthStore, plan: DatasetPlan) -> list[PlanEntry]:
    """Register a new dataset: settings, scenarios, plan and pairs. Return its entries.

    Planned runs whose key is already stored are re-used: they keep their stored run
    identifier and are marked completed.

    Raises:
        StoreSettingsError: If the store uses other oracle settings or requirements.
    """
    config = plan.config
    public.ensure_settings(config.oracle, config.requirement_set)
    stored = private.run_ids_by_key([entry.run_key for entry in plan.entries])
    remap = {
        entry.run_id: stored[entry.run_key] for entry in plan.entries if entry.run_key in stored
    }
    entries = [
        PlanEntry(
            **{
                **entry.__dict__,
                "run_id": remap.get(entry.run_id, entry.run_id),
                "status": PlanStatus.COMPLETED if entry.run_key in stored else PlanStatus.PENDING,
                "reused": entry.run_key in stored,
            }
        )
        for entry in plan.entries
    ]
    pairs = [
        Pair(
            pair.pair_index,
            remap.get(pair.nominal_run_id, pair.nominal_run_id),
            remap.get(pair.faulty_run_id, pair.faulty_run_id),
            None
            if pair.restored_run_id is None
            else remap.get(pair.restored_run_id, pair.restored_run_id),
        )
        for pair in plan.pairs
    ]
    for base in plan.base_scenarios:
        public.put_base_scenario(base)
    for variant in plan.variants:
        public.put_scenario(
            variant.scenario,
            base_scenario_id=variant.base.base_scenario_id,
            variant_index=variant.variant_index,
        )
    public.put_partitions(config.name, plan.partitions)
    private.put_dataset(config, datetime.now(UTC).isoformat(), entries, pairs)
    return entries


def execute_entry(
    entry: PlanEntry,
    config: DatasetConfig,
    dataset: str,
    public: PublicStore,
    private: GroundTruthStore,
    backend: SimulationBackend,
) -> tuple[PlanStatus, float]:
    """Simulate, judge and store one planned run. Return its plan status and wall time.

    The wall time covers simulation, evaluation and writing the run's files and public
    records; only the final catalog transaction is left out.
    """
    scenario = public.load_scenario(entry.scenario_hash)
    spec = ExperimentSpec(scenario=scenario, fault=entry.fault)
    requirements = _requirements(config, scenario)
    metadata = experiment_metadata(
        scenario, run_id=entry.run_id, backend_name=backend.name, backend_version=backend.version
    )
    started = time.perf_counter()
    try:
        run = run_experiment(spec, backend, run_id=entry.run_id, intervention=entry.intervention)
    except SimulationError as exc:
        cause = f" ({exc.__cause__!r})" if exc.__cause__ else ""
        error = f"simulation failed: {exc}{cause}"
        evaluation = SafetyEvaluator(config.oracle).invalid(
            entry.run_id, entry.scenario_hash, requirements, [error]
        )
        wall_time_s = time.perf_counter() - started
        public.put_run(
            PublicRun(
                metadata=metadata,
                scenario=scenario,
                intervention=PUBLIC_INTERVENTION,
                execution_status=ExecutionStatus.SIMULATION_FAILED,
                verdict=Verdict.INVALID,
                error=error,
            ),
            None,
        )
        public.delete_signature(entry.run_id)
        private.put_run(
            run_key=entry.run_key,
            label=ExperimentGroundTruth(
                run_id=entry.run_id,
                scenario_hash=entry.scenario_hash,
                experiment_hash=spec.experiment_hash(),
                fault=entry.fault,
                intervention=entry.intervention,
            ),
            evaluation=evaluation,
            execution_status=ExecutionStatus.SIMULATION_FAILED.value,
            trace_digest=None,
            sample_count=0,
            table=None,
            paths={},
            wall_time_s=wall_time_s,
            error=error,
            plan_update=(dataset, entry.plan_index, PlanStatus.FAILED),
        )
        return PlanStatus.FAILED, wall_time_s
    outcome = run.outcome
    result = simulation_result(outcome, metadata)
    table, evaluation = evaluate_run(
        scenario,
        result,
        outcome.trace,
        outcome.signals,
        requirements=requirements,
        config=config.oracle,
    )
    signature = None if table is None else failure_signature(evaluation, table, result)
    telemetry_path = public.write_telemetry(result)
    paths = private.write_run_files(table, outcome.trace, outcome.signals)
    public.put_run(
        PublicRun(
            metadata=metadata,
            scenario=scenario,
            intervention=PUBLIC_INTERVENTION,
            execution_status=ExecutionStatus.COMPLETED,
            verdict=evaluation.verdict,
            result=result,
        ),
        telemetry_path,
    )
    if signature is None:
        public.delete_signature(entry.run_id)
    else:
        public.put_signature(signature)
    wall_time_s = time.perf_counter() - started
    private.put_run(
        run_key=entry.run_key,
        label=run.label,
        evaluation=evaluation,
        execution_status=ExecutionStatus.COMPLETED.value,
        trace_digest=outcome.trace_digest,
        sample_count=len(outcome.samples),
        table=table,
        paths=paths,
        wall_time_s=wall_time_s,
        plan_update=(dataset, entry.plan_index, PlanStatus.COMPLETED),
    )
    return PlanStatus.COMPLETED, wall_time_s


def write_manifest(public: PublicStore, private: GroundTruthStore, dataset: str) -> DatasetManifest:
    """Write the public manifest of a dataset's runs so far, and its private record.

    The manifest lists every planned base scenario and every run that has been executed
    (completed or failed), by partition.
    """
    config = private.dataset_config(dataset)
    if config is None:
        raise KeyError(dataset)
    entries = private.plan(dataset)
    partition_of = public.partitions(dataset)
    done = {e.run_id for e in entries if e.status is not PlanStatus.PENDING}
    contents: dict[PartitionName, PartitionContents] = {}
    base_of_run: dict[str, str] = {}
    for name in PartitionName:
        bases = sorted(base for base, partition in partition_of.items() if partition is name)
        runs = sorted(
            {
                e.run_id
                for e in entries
                if e.run_id in done and partition_of[e.base_scenario_id] is name
            }
        )
        contents[name] = PartitionContents(base_scenario_ids=tuple(bases), run_ids=tuple(runs))
    for entry in entries:
        base_of_run[entry.run_id] = entry.base_scenario_id
    settings = public.settings()
    simulator = _simulator(public, sorted(done))
    manifest = DatasetManifest(
        name=dataset,
        description=config.description,
        created_at_utc=datetime.fromisoformat(private.dataset_created_at(dataset)),
        autotrace_version=__version__,
        simulator_name=simulator[0],
        simulator_version=simulator[1],
        oracle_config_name=config.oracle.name,
        oracle_config_hash=model_hash(config.oracle),
        requirement_set_name=settings.get("requirement_set_name", SCENARIO_REQUIREMENTS),
        run_count=len(done),
        partitions=contents,
    )
    public.put_dataset(manifest, base_of_run)
    private.ground_truth_record(dataset)
    return manifest


def _simulator(public: PublicStore, run_ids: Sequence[str]) -> tuple[str, str]:
    for run_id in run_ids:
        if public.has_run(run_id):
            row = public.run_row(run_id)
            return str(row["simulator_name"]), str(row["simulator_version"])
    return "highway-env", "unknown"


ProgressCallback = Callable[[int, int, PlanEntry, PlanStatus, float], None]


def generate_dataset(
    root: Path,
    config: DatasetConfig,
    backend_factory: Callable[[], SimulationBackend],
    *,
    max_runs: int | None = None,
    retry_failed: bool = False,
    allow_large: bool = False,
    progress: ProgressCallback | None = None,
) -> GenerationReport:
    """Generate, or continue generating, the dataset ``config`` in the store at ``root``.

    Args:
        root: Store root directory.
        config: The dataset recipe.
        backend_factory: Creates the simulator adapter; it is closed afterwards.
        max_runs: Execute at most this many runs in this call.
        retry_failed: Execute runs whose simulation failed before again.
        allow_large: Accept a plan with more than ``DEFAULT_MAX_PLANNED_RUNS`` runs.
        progress: Called after each run with (number done in this call, number to do,
            entry, status, wall time).

    Raises:
        DatasetConflictError: If the name is taken by a different recipe.
        PlanTooLargeError: If the plan is too large and ``allow_large`` is not set.
        StoreSettingsError: If the store uses other oracle settings or requirements.
    """
    started = time.perf_counter()
    plan = build_plan(config)
    if len(plan.entries) > DEFAULT_MAX_PLANNED_RUNS and not allow_large:
        raise PlanTooLargeError(
            f"the plan has {len(plan.entries)} runs, more than {DEFAULT_MAX_PLANNED_RUNS}; "
            "estimate the time first and pass allow_large to run it"
        )
    with PublicStore(root) as public, GroundTruthStore(root) as private:
        recorded = private.dataset_config(config.name)
        resumed = recorded is not None
        if recorded is not None and model_hash(recorded) != model_hash(config):
            raise DatasetConflictError(
                f"dataset {config.name!r} exists with another recipe; choose another name"
            )
        if recorded is None:
            register(public, private, plan)
        entries = private.plan(config.name)
        todo = [e for e in entries if e.status is PlanStatus.PENDING]
        if retry_failed:
            todo = [e for e in entries if e.status is not PlanStatus.COMPLETED]
        if max_runs is not None:
            todo = todo[: max(0, max_runs)]
        report = GenerationReport(
            dataset=config.name,
            planned_runs=len(entries),
            resumed=resumed,
            reused_runs=sum(e.reused for e in entries),
            duplicates_removed=plan.duplicates_removed,
            rejected_points={r.scenario_type.value: r.rejected for r in plan.sampling},
        )
        if todo:
            backend = backend_factory()
            try:
                for number, entry in enumerate(todo, start=1):
                    status, wall_time_s = execute_entry(
                        entry, config, config.name, public, private, backend
                    )
                    report.executed += 1
                    report.failed += status is PlanStatus.FAILED
                    report.run_wall_times_s.append(wall_time_s)
                    if progress is not None:
                        progress(number, len(todo), entry, status, wall_time_s)
            finally:
                backend.close()
        report.pending = len(private.plan(config.name, status=PlanStatus.PENDING))
        write_manifest(public, private, config.name)
    report.wall_time_s = time.perf_counter() - started
    return report
