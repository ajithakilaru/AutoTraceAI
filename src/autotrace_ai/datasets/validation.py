"""Integrity checks of a stored dataset.

:func:`validate_dataset` reads both halves of a store and reports every problem it
finds; an empty list means the dataset is complete and consistent. It checks:

* **plan**: the plan exists, has no pending runs, and has unique run keys and run ids;
* **partitions**: every base scenario is in exactly one partition, and every run (all
  variants, seeds, faults and interventions) is in the partition of its base scenario;
* **pairs**: the nominal, faulty and restored runs of a pair share the scenario and its
  seed, the nominal run has no fault, the faulty run has one and the restored run
  restores a component;
* **records**: every executed run has its public row, its label (with the planned run
  key and fault), its evaluation (with the same verdict as the public row), a failure
  signature exactly when it failed, and all its files with the recorded row counts;
* **interruptions**: no run has public records while its plan entry is still pending;
* **public catalog**: no public column names a fault, and no generated run publishes
  its planned intervention (which would name the fault's component);
* optionally (``deep``), every stored true-state trace still has its recorded digest,
  which proves that the Parquet round trip is exact.
"""

from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path

from autotrace_ai.datasets.runner import PUBLIC_INTERVENTION
from autotrace_ai.ground_truth.dataset import PlanStatus, RunRole
from autotrace_ai.ground_truth.faults import FaultType
from autotrace_ai.hashing import model_hash
from autotrace_ai.schemas.dataset import ExecutionStatus
from autotrace_ai.schemas.safety import Verdict
from autotrace_ai.storage.parquet import row_count
from autotrace_ai.storage.private import GroundTruthStore
from autotrace_ai.storage.public import PUBLIC_TABLES, PublicStore


@dataclass(frozen=True)
class ValidationReport:
    """Outcome of :func:`validate_dataset`.

    Attributes:
        dataset: Dataset name.
        checked_runs: Number of distinct planned runs checked.
        problems: Every problem found; empty if the dataset is valid.
    """

    dataset: str
    checked_runs: int
    problems: tuple[str, ...]

    @property
    def ok(self) -> bool:
        """Whether no problem was found."""
        return not self.problems


def _check_public_columns(public: PublicStore) -> list[str]:
    problems: list[str] = []
    for table in PUBLIC_TABLES:
        columns = public.connection.execute(f"DESCRIBE {table}").fetchall()
        for column in columns:
            if "fault" in column[0] or column[0] in ("role", "run_key", "experiment_hash"):
                problems.append(f"public table {table} has a column {column[0]!r}")
    return problems


def validate_dataset(root: Path, dataset: str, *, deep: bool = False) -> ValidationReport:
    """Check the dataset ``dataset`` in the store at ``root``.

    Args:
        root: Store root directory.
        dataset: Dataset name.
        deep: Also re-read every true-state trace and compare its digest.

    Raises:
        FileNotFoundError: If the store has no catalogs.
    """
    problems: list[str] = []
    with (
        PublicStore(root, read_only=True) as public,
        GroundTruthStore(root, read_only=True) as private,
    ):
        problems += _check_public_columns(public)
        config = private.dataset_config(dataset)
        if config is None:
            return ValidationReport(dataset, 0, (*problems, f"dataset {dataset!r} not found"))
        oracle_hash = model_hash(config.oracle)
        entries = private.plan(dataset)
        if not entries:
            problems.append("the plan is empty")
        pending = [e for e in entries if e.status is PlanStatus.PENDING]
        if pending:
            problems.append(f"{len(pending)} planned runs are still pending")
        keys = [e.run_key for e in entries]
        ids = [e.run_id for e in entries]
        if len(set(keys)) != len(keys):
            problems.append("the plan has repeated run keys")
        if len(set(ids)) != len(ids):
            problems.append("the plan has repeated run identifiers")
        by_id = {e.run_id: e for e in entries}

        partition_of = public.partitions(dataset)
        for entry in entries:
            if entry.base_scenario_id not in partition_of:
                problems.append(f"base scenario {entry.base_scenario_id} has no partition")
        members = public.dataset_runs(dataset)
        partitions_of_base: dict[str, set[str]] = defaultdict(set)
        for run_id, base_id, partition in members:
            partitions_of_base[base_id].add(partition.value)
            if run_id not in by_id:
                problems.append(f"run {run_id} is listed in the dataset but not planned")
            elif by_id[run_id].base_scenario_id != base_id:
                problems.append(f"run {run_id} is listed under another base scenario")
            if partition_of.get(base_id) is not partition:
                problems.append(f"run {run_id} is not in the partition of its base scenario")
        for base_id, names in partitions_of_base.items():
            if len(names) > 1:
                problems.append(f"base scenario {base_id} spans partitions {sorted(names)}")
        listed = {run_id for run_id, _, _ in members}
        for entry in entries:
            if entry.status is not PlanStatus.PENDING and entry.run_id not in listed:
                problems.append(f"executed run {entry.run_id} is missing from the manifest")

        for pair in private.pairs(dataset):
            runs = [pair.nominal_run_id, pair.faulty_run_id]
            if pair.restored_run_id is not None:
                runs.append(pair.restored_run_id)
            if any(run_id not in by_id for run_id in runs):
                problems.append(f"pair {pair.pair_index} refers to an unplanned run")
                continue
            planned = [by_id[run_id] for run_id in runs]
            if len({p.scenario_hash for p in planned}) != 1:
                problems.append(f"pair {pair.pair_index} mixes scenarios or seeds")
            nominal, faulty = planned[0], planned[1]
            if (
                nominal.fault.fault_type is not FaultType.NOMINAL
                or nominal.role is not RunRole.NOMINAL
            ):
                problems.append(f"pair {pair.pair_index}: the first run is not nominal")
            if faulty.fault.fault_type is FaultType.NOMINAL or faulty.intervention.restore_nominal:
                problems.append(f"pair {pair.pair_index}: the second run is not a fault run")
            if len(planned) == 3 and (
                planned[2].fault != faulty.fault or not planned[2].intervention.restore_nominal
            ):
                problems.append(f"pair {pair.pair_index}: the restored run does not match")

        for entry in entries:
            run_id = entry.run_id
            if entry.status is PlanStatus.PENDING:
                if public.has_run(run_id) and not entry.reused:
                    problems.append(
                        f"run {run_id} has public records but is pending (interrupted; resume)"
                    )
                continue
            if not public.has_run(run_id):
                problems.append(f"run {run_id} has no public record")
                continue
            row = public.run_row(run_id)
            try:
                label = private.load_label(run_id)
                evaluation = private.load_evaluation(run_id)
                record = private.record(run_id)
            except KeyError:
                problems.append(f"run {run_id} lacks its label, evaluation or record")
                continue
            if label.fault != entry.fault or label.intervention != entry.intervention:
                problems.append(f"run {run_id}: the label differs from the plan")
            if not label.scenario_hash == entry.scenario_hash == row["scenario_hash"]:
                problems.append(f"run {run_id}: scenario hashes differ")
            if row["intervention_json"] != PUBLIC_INTERVENTION.model_dump_json():
                problems.append(f"run {run_id}: the public record shows an intervention")
            if evaluation.verdict.value != row["verdict"]:
                problems.append(f"run {run_id}: public and private verdicts differ")
            if evaluation.config_hash != oracle_hash:
                problems.append(f"run {run_id}: judged with other oracle settings")
            has_signature = public.load_signature(run_id) is not None
            if has_signature != (evaluation.verdict is Verdict.FAIL):
                problems.append(
                    f"run {run_id}: a failure signature must exist exactly for a fail verdict"
                )
            failed = entry.status is PlanStatus.FAILED
            expected = ExecutionStatus.SIMULATION_FAILED if failed else ExecutionStatus.COMPLETED
            if row["execution_status"] != expected.value:
                problems.append(f"run {run_id}: execution status differs from the plan")
            if failed:
                if evaluation.verdict is not Verdict.INVALID:
                    problems.append(f"run {run_id}: a failed simulation must be invalid")
                continue
            files = {
                "public telemetry": row["telemetry_path"],
                "telemetry table": record["telemetry_table_path"],
                "trace": record["trace_path"],
                "signals": record["signals_path"],
            }
            for label_text, relative in files.items():
                if relative is None:
                    if label_text != "telemetry table" or evaluation.verdict is not Verdict.INVALID:
                        problems.append(f"run {run_id}: no {label_text} file recorded")
                    continue
                path = public.layout.resolve(relative)
                if not path.is_file():
                    problems.append(f"run {run_id}: {label_text} file is missing")
                    continue
                rows = row_count(path)
                expected_rows = row["sample_count"]
                if label_text == "trace":
                    expected_rows = None  # one row per vehicle and step
                if expected_rows is not None and rows != expected_rows:
                    problems.append(
                        f"run {run_id}: {label_text} has {rows} rows, expected {expected_rows}"
                    )
            if deep and record["trace_path"] is not None:
                trace = private.load_trace(run_id)
                digest = model_hash(trace, exclude={"run_id"})
                if digest != record["trace_digest"]:
                    problems.append(f"run {run_id}: stored trace digest does not match")
    return ValidationReport(dataset, len(entries), tuple(problems))
