"""The ground-truth half of a store: fault labels, true kinematics and safety evaluations.

:class:`GroundTruthStore` keeps a DuckDB catalog (``ground_truth/ground_truth.duckdb``)
and three Parquet files per run: the telemetry table (true and observed signals side
by side), the true state of every vehicle, and the signal trace (true and perceived
observation, commanded and applied action). The catalog holds the fault label of each
run, the oracle's metrics and requirement results, and the recipe, plan and pairs of
every generated dataset.

This module is part of the execution layer. Blind diagnosis must never open this half
of a store; only the offline scoring of a finished diagnosis may read its labels.
"""

from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Final

import duckdb
import pyarrow as pa

from autotrace_ai.ground_truth.dataset import (
    DatasetConfig,
    DatasetGroundTruth,
    PlanStatus,
    RunRole,
)
from autotrace_ai.ground_truth.evaluation import SafetyEvaluation
from autotrace_ai.ground_truth.faults import ExperimentGroundTruth, FaultConfig
from autotrace_ai.ground_truth.reference import (
    ActorState,
    GroundTruthTrace,
    SignalSample,
    SignalTrace,
    WorldState,
)
from autotrace_ai.ground_truth.telemetry import TelemetryRow, TelemetryTable
from autotrace_ai.hashing import model_hash, sha256_hex
from autotrace_ai.schemas.base import EGO_ACTOR_ID
from autotrace_ai.schemas.intervention import Intervention
from autotrace_ai.schemas.io import to_json
from autotrace_ai.storage.catalog import open_catalog
from autotrace_ai.storage.columns import arrow_schema, flatten, unflatten
from autotrace_ai.storage.layout import StoreLayout
from autotrace_ai.storage.parquet import read_rows, write_rows

TELEMETRY_TABLE_SCHEMA: Final = arrow_schema(TelemetryRow, leading={"run_id": pa.string()})
"""Columns of a telemetry-table file: ``run_id`` and every ``TelemetryRow`` field."""

SIGNALS_SCHEMA: Final = arrow_schema(SignalSample, leading={"run_id": pa.string()})
"""Columns of a signal-trace file: ``run_id`` and the flattened ``SignalSample``."""

TRACE_SCHEMA: Final = arrow_schema(
    ActorState,
    leading={
        "run_id": pa.string(),
        "step_index": pa.int64(),
        "time_s": pa.float64(),
        "collision": pa.bool_(),
        "actor_index": pa.int64(),
    },
)
"""Columns of a true-state trace file: one row per vehicle and control step.
``actor_index`` is 0 for the ego and 1, 2, ... for the actors in recorded order."""

METRIC_COLUMNS: Final = (
    ("min_distance", "min_distance_m"),
    ("min_time_to_collision", "min_time_to_collision_s"),
    ("min_time_headway", "min_time_headway_s"),
    ("max_brake_response_time", "max_brake_response_time_s"),
    ("max_deceleration", "max_deceleration_mps2"),
    ("max_jerk", "max_jerk_mps3"),
    ("time_below_critical_ttc", "time_below_critical_ttc_s"),
)
"""``SafetyMetrics`` field and catalog column of each metric value."""

_METRIC_DDL = "".join(
    f"    {column} DOUBLE,\n    {field}_status VARCHAR,\n" for field, column in METRIC_COLUMNS
)

_SCHEMA: Final = f"""
CREATE TABLE IF NOT EXISTS labels (
    run_id VARCHAR PRIMARY KEY,
    run_key VARCHAR NOT NULL UNIQUE,
    experiment_hash VARCHAR NOT NULL,
    scenario_hash VARCHAR NOT NULL,
    fault_type VARCHAR NOT NULL,
    fault_code VARCHAR NOT NULL,
    delay_s DOUBLE,
    bias_m DOUBLE,
    activation_time_s DOUBLE NOT NULL,
    restored_components VARCHAR[] NOT NULL,
    label_json VARCHAR NOT NULL
);
CREATE TABLE IF NOT EXISTS run_records (
    run_id VARCHAR PRIMARY KEY,
    execution_status VARCHAR NOT NULL,
    trace_digest VARCHAR,
    sample_count INTEGER NOT NULL,
    sampling_period_s DOUBLE,
    physics_time_step_s DOUBLE,
    telemetry_table_path VARCHAR,
    trace_path VARCHAR,
    signals_path VARCHAR,
    wall_time_s DOUBLE NOT NULL,
    error VARCHAR NOT NULL
);
CREATE TABLE IF NOT EXISTS evaluations (
    run_id VARCHAR PRIMARY KEY,
    config_name VARCHAR NOT NULL,
    config_hash VARCHAR NOT NULL,
    verdict VARCHAR NOT NULL,
    first_violation_time_s DOUBLE,
    collision BOOLEAN,
    collision_time_s DOUBLE,
    collision_actor_id VARCHAR,
{_METRIC_DDL}    invalid_reasons VARCHAR[] NOT NULL,
    evaluation_json VARCHAR NOT NULL
);
CREATE TABLE IF NOT EXISTS requirement_results (
    run_id VARCHAR NOT NULL,
    requirement_id VARCHAR NOT NULL,
    metric VARCHAR NOT NULL,
    status VARCHAR NOT NULL,
    threshold DOUBLE,
    value DOUBLE,
    unit VARCHAR,
    first_violation_time_s DOUBLE,
    actor_id VARCHAR,
    PRIMARY KEY (run_id, requirement_id)
);
CREATE TABLE IF NOT EXISTS datasets (
    name VARCHAR PRIMARY KEY,
    config_hash VARCHAR NOT NULL,
    seed UBIGINT NOT NULL,
    created_at_utc VARCHAR NOT NULL,
    config_json VARCHAR NOT NULL
);
CREATE TABLE IF NOT EXISTS plan (
    dataset VARCHAR NOT NULL,
    plan_index INTEGER NOT NULL,
    execution_order INTEGER NOT NULL,
    run_key VARCHAR NOT NULL,
    run_id VARCHAR NOT NULL,
    base_scenario_id VARCHAR NOT NULL,
    variant_index INTEGER NOT NULL,
    role VARCHAR NOT NULL,
    scenario_hash VARCHAR NOT NULL,
    fault_json VARCHAR NOT NULL,
    intervention_json VARCHAR NOT NULL,
    status VARCHAR NOT NULL,
    reused BOOLEAN NOT NULL,
    wall_time_s DOUBLE,
    PRIMARY KEY (dataset, plan_index)
);
CREATE TABLE IF NOT EXISTS pairs (
    dataset VARCHAR NOT NULL,
    pair_index INTEGER NOT NULL,
    nominal_run_id VARCHAR NOT NULL,
    faulty_run_id VARCHAR NOT NULL,
    restored_run_id VARCHAR,
    PRIMARY KEY (dataset, pair_index)
);
"""

PRIVATE_TABLES: Final = (
    "labels",
    "run_records",
    "evaluations",
    "requirement_results",
    "datasets",
    "plan",
    "pairs",
)
"""Tables of the ground-truth catalog."""


@dataclass(frozen=True)
class PlanEntry:
    """One planned run of a dataset.

    Attributes:
        plan_index: Position in the plan (base scenario, variant, role order).
        execution_order: Position in the seeded, shuffled execution order.
        run_key: SHA-256 of everything that determines the run: scenario hash, fault,
            intervention and software versions. Equal keys mean a duplicate run.
        run_id: Opaque run identifier.
        base_scenario_id: Base scenario the run belongs to.
        variant_index: Variant of the base scenario.
        role: Nominal, faulty or restored.
        scenario_hash: Hash of the scenario that is run.
        fault: Fault injected (nominal for nominal runs).
        intervention: Components restored to nominal.
        status: Pending, completed or failed.
        reused: Whether the run was already in the store when the plan was registered.
    """

    plan_index: int
    execution_order: int
    run_key: str
    run_id: str
    base_scenario_id: str
    variant_index: int
    role: RunRole
    scenario_hash: str
    fault: FaultConfig
    intervention: Intervention
    status: PlanStatus = PlanStatus.PENDING
    reused: bool = False


@dataclass(frozen=True)
class Pair:
    """A nominal run and a faulty run of the same scenario variant, and its restored run."""

    pair_index: int
    nominal_run_id: str
    faulty_run_id: str
    restored_run_id: str | None = None


def trace_rows(trace: GroundTruthTrace) -> list[dict[str, Any]]:
    """Return the true-state trace as long rows: one per vehicle and control step."""
    rows: list[dict[str, Any]] = []
    for state in trace.samples:
        common = {
            "run_id": trace.run_id,
            "step_index": state.step_index,
            "time_s": state.time_s,
            "collision": state.collision,
        }
        for index, actor in enumerate((state.ego, *state.actors)):
            rows.append({**common, "actor_index": index, **flatten(actor)})
    return rows


def trace_from_rows(run_id: str, rows: Sequence[dict[str, Any]]) -> GroundTruthTrace:
    """Rebuild a true-state trace from the rows of :func:`trace_rows`."""
    by_step: dict[int, list[dict[str, Any]]] = {}
    for row in rows:
        by_step.setdefault(row["step_index"], []).append(row)
    states: list[WorldState] = []
    for step_index in sorted(by_step):
        step_rows = sorted(by_step[step_index], key=lambda row: row["actor_index"])
        actors = [ActorState.model_validate(unflatten(row, ActorState)) for row in step_rows]
        if not actors or actors[0].actor_id != EGO_ACTOR_ID:
            raise ValueError(f"step {step_index} of run {run_id} has no ego row first")
        states.append(
            WorldState(
                step_index=step_index,
                time_s=step_rows[0]["time_s"],
                ego=actors[0],
                actors=tuple(actors[1:]),
                collision=step_rows[0]["collision"],
            )
        )
    return GroundTruthTrace(run_id=run_id, samples=tuple(states))


class GroundTruthStore:
    """The ground-truth DuckDB catalog and Parquet files of a store.

    Args:
        root: Store root directory; created if missing, unless ``read_only``.
        read_only: Open the catalog read-only; it must exist.

    Raises:
        FileNotFoundError: If ``read_only`` and there is no catalog.
    """

    def __init__(self, root: Path, *, read_only: bool = False) -> None:
        self.layout = StoreLayout(root)
        self._read_only = read_only
        self._con = open_catalog(self.layout.private_catalog, read_only=read_only)
        if not read_only:
            self._con.execute(_SCHEMA)

    @property
    def connection(self) -> duckdb.DuckDBPyConnection:
        """The catalog connection, for queries."""
        return self._con

    def close(self) -> None:
        """Write pending changes to the catalog file and close it."""
        if not self._read_only:
            self._con.execute("CHECKPOINT")
        self._con.close()

    def __enter__(self) -> "GroundTruthStore":
        return self

    def __exit__(self, *_: object) -> None:
        self.close()

    def _one(self, sql: str, parameters: Sequence[Any] = ()) -> tuple[Any, ...] | None:
        return self._con.execute(sql, list(parameters)).fetchone()

    def _all(self, sql: str, parameters: Sequence[Any] = ()) -> list[tuple[Any, ...]]:
        return self._con.execute(sql, list(parameters)).fetchall()

    # Per-run files.

    def write_run_files(
        self, table: TelemetryTable | None, trace: GroundTruthTrace, signals: SignalTrace
    ) -> dict[str, str]:
        """Write a run's telemetry table, trace and signal files.

        Returns:
            Relative paths keyed ``telemetry_table`` (absent without a table), ``trace``
            and ``signals``.
        """
        run_id = trace.run_id
        paths: dict[str, str] = {}
        if table is not None:
            relative = self.layout.private_telemetry(run_id)
            rows = [{"run_id": run_id, **flatten(row)} for row in table.rows]
            write_rows(self.layout.resolve(relative), rows, TELEMETRY_TABLE_SCHEMA)
            paths["telemetry_table"] = relative.as_posix()
        relative = self.layout.trace(run_id)
        write_rows(self.layout.resolve(relative), trace_rows(trace), TRACE_SCHEMA)
        paths["trace"] = relative.as_posix()
        relative = self.layout.signals(run_id)
        rows = [{"run_id": run_id, **flatten(sample)} for sample in signals.samples]
        write_rows(self.layout.resolve(relative), rows, SIGNALS_SCHEMA)
        paths["signals"] = relative.as_posix()
        return paths

    def _record(self, run_id: str) -> dict[str, Any]:
        cursor = self._con.execute("SELECT * FROM run_records WHERE run_id = ?", [run_id])
        row = cursor.fetchone()
        if row is None:
            raise KeyError(run_id)
        names = [column[0] for column in cursor.description or ()]
        return dict(zip(names, row, strict=True))

    def load_trace(self, run_id: str) -> GroundTruthTrace:
        """Return the true-state trace of a run.

        Raises:
            KeyError: If the run has no trace.
        """
        path = self._record(run_id)["trace_path"]
        if path is None:
            raise KeyError(run_id)
        return trace_from_rows(run_id, read_rows(self.layout.resolve(path)))

    def load_signals(self, run_id: str) -> SignalTrace:
        """Return the signal trace of a run.

        Raises:
            KeyError: If the run has no signal trace.
        """
        path = self._record(run_id)["signals_path"]
        if path is None:
            raise KeyError(run_id)
        rows = read_rows(self.layout.resolve(path))
        samples = [SignalSample.model_validate(unflatten(r, SignalSample)) for r in rows]
        return SignalTrace(run_id=run_id, samples=tuple(samples))

    def load_telemetry_table(self, run_id: str, scenario_hash: str) -> TelemetryTable:
        """Return the telemetry table of a run.

        Raises:
            KeyError: If the run has no telemetry table.
        """
        record = self._record(run_id)
        if record["telemetry_table_path"] is None:
            raise KeyError(run_id)
        rows = read_rows(self.layout.resolve(record["telemetry_table_path"]))
        return TelemetryTable(
            run_id=run_id,
            scenario_hash=scenario_hash,
            sampling_period_s=record["sampling_period_s"],
            physics_time_step_s=record["physics_time_step_s"],
            rows=tuple(TelemetryRow.model_validate(unflatten(r, TelemetryRow)) for r in rows),
        )

    # Catalog records of a run, written together in one transaction.

    def put_run(
        self,
        *,
        run_key: str,
        label: ExperimentGroundTruth,
        evaluation: SafetyEvaluation,
        execution_status: str,
        trace_digest: str | None,
        sample_count: int,
        table: TelemetryTable | None,
        paths: dict[str, str],
        wall_time_s: float,
        error: str = "",
        plan_update: tuple[str, int, PlanStatus] | None = None,
    ) -> None:
        """Record a run's label, record, evaluation and requirement results atomically.

        Args:
            run_key: Duplicate key of the run (see :class:`PlanEntry`).
            label: The run's fault label.
            evaluation: The oracle's evaluation.
            execution_status: ``completed`` or ``simulation_failed``.
            trace_digest: Digest of the true-state trace; ``None`` without a trace.
            sample_count: Number of control steps recorded.
            table: The telemetry table, for its sampling period and physics step.
            paths: Relative file paths from :meth:`write_run_files`.
            wall_time_s: Wall-clock time of the simulation and evaluation.
            error: Error message of a failed simulation.
            plan_update: ``(dataset, plan_index, status)`` of the plan entry to mark in
                the same transaction, so a run counts as done exactly when it is stored.
        """
        fault = label.fault
        metrics = evaluation.metrics
        metric_values: list[Any] = []
        for field, _ in METRIC_COLUMNS:
            value = None if metrics is None else getattr(metrics, field)
            metric_values += [
                None if value is None else value.value,
                None if value is None else value.status.value,
            ]
        self._con.execute("BEGIN TRANSACTION")
        try:
            # labels has two unique keys, so INSERT OR REPLACE is ambiguous in DuckDB.
            self._con.execute("DELETE FROM labels WHERE run_id = ?", [label.run_id])
            self._con.execute(
                "INSERT INTO labels VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
                [
                    label.run_id,
                    run_key,
                    label.experiment_hash,
                    label.scenario_hash,
                    fault.fault_type.value,
                    fault.fault_type.code,
                    fault.delay_s,
                    fault.bias_m,
                    fault.activation_time_s,
                    [component.value for component in label.intervention.restore_nominal],
                    label.model_dump_json(),
                ],
            )
            self._con.execute(
                "INSERT OR REPLACE INTO run_records VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
                [
                    label.run_id,
                    execution_status,
                    trace_digest,
                    sample_count,
                    None if table is None else table.sampling_period_s,
                    None if table is None else table.physics_time_step_s,
                    paths.get("telemetry_table"),
                    paths.get("trace"),
                    paths.get("signals"),
                    wall_time_s,
                    error[:2000],
                ],
            )
            placeholders = ", ".join("?" * (10 + 2 * len(METRIC_COLUMNS)))
            self._con.execute(
                f"INSERT OR REPLACE INTO evaluations VALUES ({placeholders})",
                [
                    evaluation.run_id,
                    evaluation.config_name,
                    evaluation.config_hash,
                    evaluation.verdict.value,
                    evaluation.first_violation_time_s,
                    None if metrics is None else metrics.collision,
                    None if metrics is None else metrics.collision_time_s,
                    None if metrics is None else metrics.collision_actor_id,
                    *metric_values,
                    list(evaluation.invalid_reasons),
                    evaluation.model_dump_json(),
                ],
            )
            self._con.execute(
                "DELETE FROM requirement_results WHERE run_id = ?", [evaluation.run_id]
            )
            results = [
                [
                    evaluation.run_id,
                    result.requirement_id,
                    result.metric.value,
                    result.status.value,
                    result.threshold,
                    result.value,
                    None if result.unit is None else result.unit.value,
                    result.first_violation_time_s,
                    result.actor_id,
                ]
                for result in evaluation.requirement_results
            ]
            if results:
                self._con.executemany(
                    "INSERT INTO requirement_results VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)", results
                )
            if plan_update is not None:
                dataset, plan_index, status = plan_update
                self._con.execute(
                    "UPDATE plan SET status = ?, wall_time_s = ? "
                    "WHERE dataset = ? AND plan_index = ?",
                    [status.value, wall_time_s, dataset, plan_index],
                )
            self._con.execute("COMMIT")
        except Exception:
            self._con.execute("ROLLBACK")
            raise

    def has_run(self, run_id: str) -> bool:
        """Return whether a run has a label."""
        return self._one("SELECT 1 FROM labels WHERE run_id = ?", [run_id]) is not None

    def run_ids_by_key(self, run_keys: Sequence[str]) -> dict[str, str]:
        """Return the stored run identifier of each given run key that is already stored."""
        if not run_keys:
            return {}
        rows = self._all(
            "SELECT run_key, run_id FROM labels WHERE run_key IN (SELECT unnest(?))",
            [list(run_keys)],
        )
        return {key: run_id for key, run_id in rows}

    def load_label(self, run_id: str) -> ExperimentGroundTruth:
        """Return the fault label of a run.

        Raises:
            KeyError: If the run has no label.
        """
        row = self._one("SELECT label_json FROM labels WHERE run_id = ?", [run_id])
        if row is None:
            raise KeyError(run_id)
        return ExperimentGroundTruth.model_validate_json(row[0])

    def load_evaluation(self, run_id: str) -> SafetyEvaluation:
        """Return the safety evaluation of a run.

        Raises:
            KeyError: If the run has not been evaluated.
        """
        row = self._one("SELECT evaluation_json FROM evaluations WHERE run_id = ?", [run_id])
        if row is None:
            raise KeyError(run_id)
        return SafetyEvaluation.model_validate_json(row[0])

    def trace_digest(self, run_id: str) -> str | None:
        """Return the stored trace digest of a run.

        Raises:
            KeyError: If the run is not recorded.
        """
        digest = self._record(run_id)["trace_digest"]
        return None if digest is None else str(digest)

    def record(self, run_id: str) -> dict[str, Any]:
        """Return the run record (status, digest, file paths, wall time) of a run.

        Raises:
            KeyError: If the run is not recorded.
        """
        return self._record(run_id)

    # Datasets, plans and pairs.

    def put_dataset(
        self,
        config: DatasetConfig,
        created_at_utc: str,
        entries: Sequence[PlanEntry],
        pairs: Sequence[Pair],
    ) -> None:
        """Record a new dataset with its plan and pairs, in one transaction.

        Raises:
            ValueError: If a dataset of that name is already recorded.
        """
        if self.dataset_config(config.name) is not None:
            raise ValueError(f"dataset {config.name!r} is already recorded")
        self._con.execute("BEGIN TRANSACTION")
        try:
            self._con.execute(
                "INSERT INTO datasets VALUES (?, ?, ?, ?, ?)",
                [
                    config.name,
                    model_hash(config),
                    config.seed,
                    created_at_utc,
                    config.model_dump_json(),
                ],
            )
            if entries:
                self._con.executemany(
                    "INSERT INTO plan VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
                    [
                        [
                            config.name,
                            e.plan_index,
                            e.execution_order,
                            e.run_key,
                            e.run_id,
                            e.base_scenario_id,
                            e.variant_index,
                            e.role.value,
                            e.scenario_hash,
                            e.fault.model_dump_json(),
                            e.intervention.model_dump_json(),
                            e.status.value,
                            e.reused,
                            None,
                        ]
                        for e in entries
                    ],
                )
            if pairs:
                self._con.executemany(
                    "INSERT INTO pairs VALUES (?, ?, ?, ?, ?)",
                    [
                        [
                            config.name,
                            p.pair_index,
                            p.nominal_run_id,
                            p.faulty_run_id,
                            p.restored_run_id,
                        ]
                        for p in pairs
                    ],
                )
            self._con.execute("COMMIT")
        except Exception:
            self._con.execute("ROLLBACK")
            raise

    def dataset_config(self, dataset: str) -> DatasetConfig | None:
        """Return the recipe of a recorded dataset, or ``None`` if there is none."""
        row = self._one("SELECT config_json FROM datasets WHERE name = ?", [dataset])
        return None if row is None else DatasetConfig.model_validate_json(row[0])

    def dataset_created_at(self, dataset: str) -> str:
        """Return when a dataset was registered, as an ISO 8601 string.

        Raises:
            KeyError: If the dataset is not recorded.
        """
        row = self._one("SELECT created_at_utc FROM datasets WHERE name = ?", [dataset])
        if row is None:
            raise KeyError(dataset)
        return str(row[0])

    def dataset_names(self) -> list[str]:
        """Return the names of the recorded datasets, sorted."""
        return [row[0] for row in self._all("SELECT name FROM datasets ORDER BY name")]

    def plan(self, dataset: str, *, status: PlanStatus | None = None) -> list[PlanEntry]:
        """Return a dataset's plan entries in execution order, optionally of one status."""
        sql = (
            "SELECT plan_index, execution_order, run_key, run_id, base_scenario_id, "
            "variant_index, role, scenario_hash, fault_json, intervention_json, status, "
            "reused FROM plan WHERE dataset = ?"
        )
        parameters: list[Any] = [dataset]
        if status is not None:
            sql += " AND status = ?"
            parameters.append(status.value)
        rows = self._all(sql + " ORDER BY execution_order", parameters)
        return [
            PlanEntry(
                plan_index=row[0],
                execution_order=row[1],
                run_key=row[2],
                run_id=row[3],
                base_scenario_id=row[4],
                variant_index=row[5],
                role=RunRole(row[6]),
                scenario_hash=row[7],
                fault=FaultConfig.model_validate_json(row[8]),
                intervention=Intervention.model_validate_json(row[9]),
                status=PlanStatus(row[10]),
                reused=row[11],
            )
            for row in rows
        ]

    def mark(self, dataset: str, plan_index: int, status: PlanStatus) -> None:
        """Set the status of one plan entry."""
        self._con.execute(
            "UPDATE plan SET status = ? WHERE dataset = ? AND plan_index = ?",
            [status.value, dataset, plan_index],
        )

    def pairs(self, dataset: str) -> list[Pair]:
        """Return the pairs of a dataset, in order."""
        rows = self._all(
            "SELECT pair_index, nominal_run_id, faulty_run_id, restored_run_id FROM pairs "
            "WHERE dataset = ? ORDER BY pair_index",
            [dataset],
        )
        return [Pair(*row) for row in rows]

    def dataset_digest(self, dataset: str) -> str | None:
        """Return the result digest of a dataset, or ``None`` while runs are pending.

        SHA-256 over ``run_id:trace_digest:verdict`` lines of every planned run, sorted
        by run identifier.
        """
        rows = self._all(
            "SELECT DISTINCT p.run_id, p.status, r.trace_digest, e.verdict FROM plan p "
            "LEFT JOIN run_records r ON r.run_id = p.run_id "
            "LEFT JOIN evaluations e ON e.run_id = p.run_id "
            "WHERE p.dataset = ? ORDER BY p.run_id",
            [dataset],
        )
        if not rows or any(row[1] == PlanStatus.PENDING.value for row in rows):
            return None
        text = "\n".join(f"{run_id}:{digest}:{verdict}" for run_id, _, digest, verdict in rows)
        return sha256_hex(text)

    def ground_truth_record(self, dataset: str) -> DatasetGroundTruth:
        """Return the private record of a dataset and write it to its manifest file.

        Raises:
            KeyError: If the dataset is not recorded.
        """
        config = self.dataset_config(dataset)
        if config is None:
            raise KeyError(dataset)
        counts = self._one(
            "SELECT count(DISTINCT run_id), count(DISTINCT run_id) FILTER "
            "(WHERE status <> 'pending') FROM plan WHERE dataset = ?",
            [dataset],
        )
        planned, completed = counts if counts is not None else (0, 0)
        record = DatasetGroundTruth(
            config=config,
            config_hash=model_hash(config),
            planned_runs=planned,
            completed_runs=completed,
            dataset_digest=self.dataset_digest(dataset),
        )
        path = self.layout.private_manifest(dataset)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(to_json(record), encoding="utf-8", newline="\n")
        return record


__all__ = [
    "METRIC_COLUMNS",
    "PRIVATE_TABLES",
    "GroundTruthStore",
    "Pair",
    "PlanEntry",
    "trace_from_rows",
    "trace_rows",
]
