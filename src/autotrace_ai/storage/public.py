"""The public half of a store: what a blind diagnosis may read.

:class:`PublicStore` keeps a DuckDB catalog (``public/catalog.duckdb``) and one Parquet
file of public telemetry per run. It holds scenarios, base scenarios, run metadata and
execution status, the oracle's verdict and the public failure signature of each run,
dataset manifests and partitions, and the investigations and counterfactual
experiments that later phases will record.

Nothing here comes from or reveals the fault configuration: this module imports no
ground truth, and ``tests/integration/test_boundary.py`` checks that. The verdict and the failure
signature are derived from true kinematics by the safety oracle, but say only whether
and how a run failed, which is what the blind side is meant to learn.
"""

import json
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Final

import duckdb
import pyarrow as pa

from autotrace_ai.hashing import model_hash
from autotrace_ai.schemas.dataset import (
    BaseScenario,
    CounterfactualExperiment,
    DatasetManifest,
    ExecutionStatus,
    Investigation,
    PartitionName,
)
from autotrace_ai.schemas.failure import FailureSignature
from autotrace_ai.schemas.intervention import Intervention
from autotrace_ai.schemas.io import to_json
from autotrace_ai.schemas.safety import RequirementSet, SafetyEvaluationConfig, Verdict
from autotrace_ai.schemas.scenario import ScenarioConfig
from autotrace_ai.schemas.telemetry import (
    ExperimentMetadata,
    SimulationResult,
    TelemetrySample,
    TerminationReason,
)
from autotrace_ai.storage.catalog import open_catalog
from autotrace_ai.storage.columns import arrow_schema, flatten, unflatten
from autotrace_ai.storage.layout import StoreLayout
from autotrace_ai.storage.parquet import read_rows, write_rows

TELEMETRY_SCHEMA: Final = arrow_schema(TelemetrySample, leading={"run_id": pa.string()})
"""Columns of a public telemetry file: ``run_id`` and the flattened ``TelemetrySample``."""

SCENARIO_REQUIREMENTS: Final = "scenario"
"""Requirement set name meaning: each scenario's own requirements."""

_SCHEMA: Final = """
CREATE TABLE IF NOT EXISTS store_info (
    key VARCHAR PRIMARY KEY,
    value VARCHAR NOT NULL
);
CREATE TABLE IF NOT EXISTS base_scenarios (
    base_scenario_id VARCHAR PRIMARY KEY,
    scenario_type VARCHAR NOT NULL,
    sampling_method VARCHAR NOT NULL,
    parameters_json VARCHAR NOT NULL
);
CREATE TABLE IF NOT EXISTS scenarios (
    scenario_hash VARCHAR PRIMARY KEY,
    base_scenario_id VARCHAR,
    variant_index INTEGER,
    scenario_type VARCHAR NOT NULL,
    name VARCHAR NOT NULL,
    seed UBIGINT NOT NULL,
    controller_name VARCHAR NOT NULL,
    controller_hash VARCHAR NOT NULL,
    duration_s DOUBLE NOT NULL,
    scenario_json VARCHAR NOT NULL
);
CREATE TABLE IF NOT EXISTS runs (
    run_id VARCHAR PRIMARY KEY,
    scenario_hash VARCHAR NOT NULL,
    scenario_type VARCHAR NOT NULL,
    seed UBIGINT NOT NULL,
    controller_name VARCHAR NOT NULL,
    controller_hash VARCHAR NOT NULL,
    simulator_name VARCHAR NOT NULL,
    simulator_version VARCHAR NOT NULL,
    autotrace_version VARCHAR NOT NULL,
    dependency_versions_json VARCHAR NOT NULL,
    intervention_json VARCHAR NOT NULL,
    execution_status VARCHAR NOT NULL,
    error VARCHAR NOT NULL,
    termination_reason VARCHAR,
    collision_time_s DOUBLE,
    sample_count INTEGER NOT NULL,
    verdict VARCHAR NOT NULL,
    telemetry_path VARCHAR,
    created_at_utc VARCHAR NOT NULL,
    metadata_json VARCHAR NOT NULL
);
CREATE TABLE IF NOT EXISTS failure_signatures (
    run_id VARCHAR PRIMARY KEY,
    scenario_hash VARCHAR NOT NULL,
    failure_mode VARCHAR NOT NULL,
    first_violation_time_s DOUBLE NOT NULL,
    affected_actor_id VARCHAR,
    violated_requirement_ids VARCHAR[] NOT NULL,
    signature_json VARCHAR NOT NULL
);
CREATE TABLE IF NOT EXISTS datasets (
    name VARCHAR PRIMARY KEY,
    created_at_utc VARCHAR NOT NULL,
    run_count INTEGER NOT NULL,
    manifest_json VARCHAR NOT NULL
);
CREATE TABLE IF NOT EXISTS dataset_partitions (
    dataset VARCHAR NOT NULL,
    base_scenario_id VARCHAR NOT NULL,
    partition VARCHAR NOT NULL,
    PRIMARY KEY (dataset, base_scenario_id)
);
CREATE TABLE IF NOT EXISTS dataset_runs (
    dataset VARCHAR NOT NULL,
    run_id VARCHAR NOT NULL,
    base_scenario_id VARCHAR NOT NULL,
    partition VARCHAR NOT NULL,
    PRIMARY KEY (dataset, run_id)
);
CREATE TABLE IF NOT EXISTS investigations (
    investigation_id VARCHAR PRIMARY KEY,
    target_run_id VARCHAR NOT NULL,
    created_at_utc VARCHAR NOT NULL,
    finding_status VARCHAR NOT NULL,
    hypothesis VARCHAR NOT NULL,
    record_json VARCHAR NOT NULL
);
CREATE TABLE IF NOT EXISTS counterfactual_experiments (
    experiment_id VARCHAR PRIMARY KEY,
    investigation_id VARCHAR NOT NULL,
    original_run_id VARCHAR NOT NULL,
    counterfactual_run_id VARCHAR,
    created_at_utc VARCHAR NOT NULL,
    record_json VARCHAR NOT NULL
);
"""

PUBLIC_TABLES: Final = (
    "store_info",
    "base_scenarios",
    "scenarios",
    "runs",
    "failure_signatures",
    "datasets",
    "dataset_partitions",
    "dataset_runs",
    "investigations",
    "counterfactual_experiments",
)
"""Tables of the public catalog."""


class StoreSettingsError(ValueError):
    """The store was created with other oracle settings or another requirement set."""


@dataclass(frozen=True)
class PublicRun:
    """The public record of one executed run.

    Attributes:
        metadata: Run metadata; present even if the simulation failed.
        scenario: The scenario that was run.
        intervention: Components restored to nominal in this run.
        execution_status: Whether the simulation finished.
        verdict: The oracle's verdict; ``invalid`` if the simulation failed.
        result: The public record with telemetry; ``None`` if the simulation failed.
        error: Error message of a failed simulation; empty otherwise.
    """

    metadata: ExperimentMetadata
    scenario: ScenarioConfig
    intervention: Intervention
    execution_status: ExecutionStatus
    verdict: Verdict
    result: SimulationResult | None = None
    error: str = ""


class PublicStore:
    """The public DuckDB catalog and Parquet telemetry of a store.

    Args:
        root: Store root directory; created if missing, unless ``read_only``.
        read_only: Open the catalog read-only; it must exist.

    Raises:
        FileNotFoundError: If ``read_only`` and there is no catalog.
    """

    def __init__(self, root: Path, *, read_only: bool = False) -> None:
        self.layout = StoreLayout(root)
        self._read_only = read_only
        self._con = open_catalog(self.layout.public_catalog, read_only=read_only)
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

    def __enter__(self) -> "PublicStore":
        return self

    def __exit__(self, *_: object) -> None:
        self.close()

    def _one(self, sql: str, parameters: Sequence[Any] = ()) -> tuple[Any, ...] | None:
        return self._con.execute(sql, list(parameters)).fetchone()

    def _all(self, sql: str, parameters: Sequence[Any] = ()) -> list[tuple[Any, ...]]:
        return self._con.execute(sql, list(parameters)).fetchall()

    # Store-wide oracle settings.

    def ensure_settings(
        self, oracle: SafetyEvaluationConfig, requirement_set: RequirementSet | None
    ) -> None:
        """Record the store's oracle settings, or check that they match the recorded ones.

        Every run in a store is judged by the same oracle settings and requirement set,
        so that verdicts are comparable and a run can be re-used by several datasets.

        Raises:
            StoreSettingsError: If the store was created with other settings.
        """
        wanted = {
            "oracle_config_hash": model_hash(oracle),
            "oracle_config_name": oracle.name,
            "requirement_set_hash": (
                SCENARIO_REQUIREMENTS if requirement_set is None else model_hash(requirement_set)
            ),
            "requirement_set_name": (
                SCENARIO_REQUIREMENTS if requirement_set is None else requirement_set.name
            ),
        }
        recorded = dict(self._all("SELECT key, value FROM store_info"))
        if not recorded:
            self._con.executemany(
                "INSERT INTO store_info VALUES (?, ?)", [list(item) for item in wanted.items()]
            )
            return
        for key in ("oracle_config_hash", "requirement_set_hash"):
            if recorded.get(key) != wanted[key]:
                raise StoreSettingsError(
                    f"the store was created with {key} {recorded.get(key)}, not {wanted[key]}; "
                    "use another store for other oracle settings or requirements"
                )

    def settings(self) -> dict[str, str]:
        """Return the store's recorded oracle settings (empty for a new store)."""
        return dict(self._all("SELECT key, value FROM store_info"))

    # Scenarios.

    def put_base_scenario(self, base: BaseScenario) -> None:
        """Record a base scenario; recording it again changes nothing."""
        self._con.execute(
            "INSERT OR IGNORE INTO base_scenarios VALUES (?, ?, ?, ?)",
            [
                base.base_scenario_id,
                base.scenario_type.value,
                base.sampling_method.value,
                json.dumps(base.parameters, sort_keys=True),
            ],
        )

    def put_scenario(
        self,
        scenario: ScenarioConfig,
        *,
        base_scenario_id: str | None = None,
        variant_index: int | None = None,
    ) -> str:
        """Record a scenario and return its hash; recording it again changes nothing."""
        scenario_hash = scenario.scenario_hash()
        self._con.execute(
            "INSERT OR IGNORE INTO scenarios VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
            [
                scenario_hash,
                base_scenario_id,
                variant_index,
                scenario.scenario_type.value,
                scenario.name,
                scenario.simulation.seed,
                scenario.controller.parameters.name,
                model_hash(scenario.controller),
                scenario.simulation.duration_s,
                scenario.model_dump_json(),
            ],
        )
        return scenario_hash

    def load_scenario(self, scenario_hash: str) -> ScenarioConfig:
        """Return a recorded scenario.

        Raises:
            KeyError: If it is not recorded.
        """
        row = self._one(
            "SELECT scenario_json FROM scenarios WHERE scenario_hash = ?", [scenario_hash]
        )
        if row is None:
            raise KeyError(scenario_hash)
        return ScenarioConfig.model_validate_json(row[0])

    def load_base_scenario(self, base_scenario_id: str) -> BaseScenario:
        """Return a recorded base scenario.

        Raises:
            KeyError: If it is not recorded.
        """
        row = self._one(
            "SELECT scenario_type, sampling_method, parameters_json FROM base_scenarios "
            "WHERE base_scenario_id = ?",
            [base_scenario_id],
        )
        if row is None:
            raise KeyError(base_scenario_id)
        return BaseScenario(
            base_scenario_id=base_scenario_id,
            scenario_type=row[0],
            sampling_method=row[1],
            parameters=json.loads(row[2]),
        )

    # Runs.

    def write_telemetry(self, result: SimulationResult) -> str:
        """Write a run's public telemetry file and return its path relative to the root."""
        run_id = result.metadata.run_id
        relative = self.layout.public_telemetry(run_id)
        rows = [{"run_id": run_id, **flatten(sample)} for sample in result.samples]
        write_rows(self.layout.resolve(relative), rows, TELEMETRY_SCHEMA)
        return relative.as_posix()

    def put_run(self, run: PublicRun, telemetry_path: str | None) -> None:
        """Record a run, replacing an earlier record with the same identifier.

        Write the telemetry first with :meth:`write_telemetry`, so that a recorded run
        always has its file.
        """
        metadata = run.metadata
        result = run.result
        self._con.execute(
            "INSERT OR REPLACE INTO runs VALUES "
            "(?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
            [
                metadata.run_id,
                metadata.scenario_hash,
                metadata.scenario_type.value,
                metadata.seed,
                run.scenario.controller.parameters.name,
                model_hash(run.scenario.controller),
                metadata.backend_name,
                metadata.backend_version,
                metadata.autotrace_version,
                json.dumps(metadata.dependency_versions, sort_keys=True),
                run.intervention.model_dump_json(),
                run.execution_status.value,
                run.error[:2000],
                None if result is None else result.termination_reason.value,
                None if result is None else result.collision_time_s,
                0 if result is None else len(result.samples),
                run.verdict.value,
                telemetry_path,
                metadata.created_at_utc.isoformat(),
                metadata.model_dump_json(),
            ],
        )

    def put_signature(self, signature: FailureSignature) -> None:
        """Record the failure signature of a run, replacing an earlier one."""
        self._con.execute(
            "INSERT OR REPLACE INTO failure_signatures VALUES (?, ?, ?, ?, ?, ?, ?)",
            [
                signature.run_id,
                signature.scenario_hash,
                signature.failure_mode.value,
                signature.first_violation_time_s,
                signature.affected_actor_id,
                list(signature.violated_requirement_ids),
                signature.model_dump_json(),
            ],
        )

    def delete_signature(self, run_id: str) -> None:
        """Remove the failure signature of a run, if any."""
        self._con.execute("DELETE FROM failure_signatures WHERE run_id = ?", [run_id])

    def has_run(self, run_id: str) -> bool:
        """Return whether a run is recorded."""
        return self._one("SELECT 1 FROM runs WHERE run_id = ?", [run_id]) is not None

    def run_ids(self) -> list[str]:
        """Return every recorded run identifier, sorted."""
        return [row[0] for row in self._all("SELECT run_id FROM runs ORDER BY run_id")]

    def run_index(self) -> list[dict[str, Any]]:
        """Return one row per run with its outcome, newest first, for browsing.

        The failure columns are ``None`` for a run that did not fail.
        """
        names = (
            "run_id",
            "scenario_type",
            "verdict",
            "failure_mode",
            "first_violation_time_s",
            "violated_requirement_ids",
            "termination_reason",
            "collision_time_s",
            "seed",
            "scenario_hash",
            "simulator_name",
            "simulator_version",
            "autotrace_version",
            "created_at_utc",
        )
        failure = {"failure_mode", "first_violation_time_s", "violated_requirement_ids"}
        columns = ", ".join(f"{'f' if n in failure else 'r'}.{n}" for n in names)
        rows = self._all(
            f"SELECT {columns} FROM runs r LEFT JOIN failure_signatures f USING (run_id) "
            "ORDER BY r.created_at_utc DESC, r.run_id"
        )
        return [dict(zip(names, row, strict=True)) for row in rows]

    def run_row(self, run_id: str) -> dict[str, Any]:
        """Return the catalog row of a run as a dictionary.

        Raises:
            KeyError: If the run is not recorded.
        """
        cursor = self._con.execute("SELECT * FROM runs WHERE run_id = ?", [run_id])
        row = cursor.fetchone()
        if row is None:
            raise KeyError(run_id)
        names = [column[0] for column in cursor.description or ()]
        return dict(zip(names, row, strict=True))

    def load_metadata(self, run_id: str) -> ExperimentMetadata:
        """Return the metadata of a recorded run.

        Raises:
            KeyError: If the run is not recorded.
        """
        return ExperimentMetadata.model_validate_json(self.run_row(run_id)["metadata_json"])

    def load_result(self, run_id: str) -> SimulationResult | None:
        """Return the public record of a run with its telemetry, or ``None`` without telemetry.

        Raises:
            KeyError: If the run is not recorded.
        """
        row = self.run_row(run_id)
        if row["telemetry_path"] is None:
            return None
        rows = read_rows(self.layout.resolve(row["telemetry_path"]))
        samples = [TelemetrySample.model_validate(unflatten(r, TelemetrySample)) for r in rows]
        return SimulationResult(
            metadata=ExperimentMetadata.model_validate_json(row["metadata_json"]),
            samples=tuple(samples),
            termination_reason=TerminationReason(row["termination_reason"]),
            collision_time_s=row["collision_time_s"],
        )

    def load_signature(self, run_id: str) -> FailureSignature | None:
        """Return the failure signature of a run, or ``None`` if it did not fail."""
        row = self._one("SELECT signature_json FROM failure_signatures WHERE run_id = ?", [run_id])
        return None if row is None else FailureSignature.model_validate_json(row[0])

    def failed_runs(
        self, *, scenario_type: str | None = None, failure_mode: str | None = None
    ) -> list[FailureSignature]:
        """Return the failure signatures of failed runs, optionally of one kind, by run."""
        sql = (
            "SELECT signature_json FROM failure_signatures JOIN runs USING (run_id) "
            "WHERE (? IS NULL OR scenario_type = ?) AND (? IS NULL OR failure_mode = ?) "
            "ORDER BY run_id"
        )
        rows = self._all(sql, [scenario_type, scenario_type, failure_mode, failure_mode])
        return [FailureSignature.model_validate_json(row[0]) for row in rows]

    def datasets_of(self, run_id: str) -> list[str]:
        """Return the names of the datasets that hold a run, sorted."""
        rows = self._all(
            "SELECT dataset FROM dataset_runs WHERE run_id = ? ORDER BY dataset", [run_id]
        )
        return [row[0] for row in rows]

    def telemetry_files(self, run_ids: Sequence[str] | None = None) -> list[Path]:
        """Return the telemetry files of the given runs (all runs if ``None``), sorted by run."""
        sql = "SELECT telemetry_path FROM runs WHERE telemetry_path IS NOT NULL"
        rows = self._all(sql + " ORDER BY run_id")
        wanted = None if run_ids is None else set(run_ids)
        return [
            self.layout.resolve(path)
            for (path,) in rows
            if wanted is None or Path(path).stem in wanted
        ]

    def query_telemetry(
        self, sql: str, run_ids: Sequence[str] | None = None
    ) -> list[tuple[Any, ...]]:
        """Run ``sql`` over the telemetry of several runs without loading them in Python.

        ``sql`` refers to the telemetry as ``telemetry``, for example
        ``SELECT run_id, min(ego__speed_mps) FROM telemetry GROUP BY run_id``. DuckDB
        reads the Parquet files directly.

        Raises:
            ValueError: If there is no telemetry to query.
        """
        files = self.telemetry_files(run_ids)
        if not files:
            raise ValueError("no telemetry files to query")
        listed = ", ".join("'" + path.as_posix().replace("'", "''") + "'" for path in files)
        self._con.execute(
            f"CREATE OR REPLACE TEMP VIEW telemetry AS SELECT * FROM read_parquet([{listed}])"
        )
        return self._all(sql)

    # Datasets.

    def put_dataset(self, manifest: DatasetManifest, base_of_run: dict[str, str]) -> None:
        """Record a dataset manifest and its run memberships, replacing earlier ones.

        Args:
            manifest: The public manifest.
            base_of_run: Base scenario of every run in the manifest.
        """
        self._con.execute("BEGIN TRANSACTION")
        try:
            self._con.execute("DELETE FROM dataset_runs WHERE dataset = ?", [manifest.name])
            self._con.execute(
                "INSERT OR REPLACE INTO datasets VALUES (?, ?, ?, ?)",
                [
                    manifest.name,
                    manifest.created_at_utc.isoformat(),
                    manifest.run_count,
                    manifest.model_dump_json(),
                ],
            )
            memberships = [
                [manifest.name, run_id, base_of_run[run_id], partition.value]
                for partition, contents in manifest.partitions.items()
                for run_id in contents.run_ids
            ]
            if memberships:
                self._con.executemany("INSERT INTO dataset_runs VALUES (?, ?, ?, ?)", memberships)
            self._con.execute("COMMIT")
        except Exception:
            self._con.execute("ROLLBACK")
            raise
        path = self.layout.public_manifest(manifest.name)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(to_json(manifest), encoding="utf-8", newline="\n")

    def put_partitions(self, dataset: str, partitions: dict[str, PartitionName]) -> None:
        """Record the partition of every base scenario of a dataset, replacing earlier ones."""
        self._con.execute("DELETE FROM dataset_partitions WHERE dataset = ?", [dataset])
        rows = [[dataset, base, name.value] for base, name in sorted(partitions.items())]
        if rows:
            self._con.executemany("INSERT INTO dataset_partitions VALUES (?, ?, ?)", rows)

    def partitions(self, dataset: str) -> dict[str, PartitionName]:
        """Return the partition of every base scenario of a dataset."""
        rows = self._all(
            "SELECT base_scenario_id, partition FROM dataset_partitions WHERE dataset = ? "
            "ORDER BY base_scenario_id",
            [dataset],
        )
        return {base: PartitionName(name) for base, name in rows}

    def dataset_names(self) -> list[str]:
        """Return the names of the recorded datasets, sorted."""
        return [row[0] for row in self._all("SELECT name FROM datasets ORDER BY name")]

    def load_manifest(self, dataset: str) -> DatasetManifest:
        """Return the manifest of a dataset.

        Raises:
            KeyError: If the dataset is not recorded.
        """
        row = self._one("SELECT manifest_json FROM datasets WHERE name = ?", [dataset])
        if row is None:
            raise KeyError(dataset)
        return DatasetManifest.model_validate_json(row[0])

    def dataset_runs(
        self, dataset: str, partition: PartitionName | None = None
    ) -> list[tuple[str, str, PartitionName]]:
        """Return ``(run_id, base_scenario_id, partition)`` of a dataset's runs, sorted."""
        sql = "SELECT run_id, base_scenario_id, partition FROM dataset_runs WHERE dataset = ?"
        parameters: list[Any] = [dataset]
        if partition is not None:
            sql += " AND partition = ?"
            parameters.append(partition.value)
        rows = self._all(sql + " ORDER BY run_id", parameters)
        return [(run_id, base, PartitionName(name)) for run_id, base, name in rows]

    # Investigations and counterfactual experiments (filled in from Phase 8).

    def put_investigation(self, investigation: Investigation) -> None:
        """Record an investigation, replacing an earlier one with the same identifier."""
        self._con.execute(
            "INSERT OR REPLACE INTO investigations VALUES (?, ?, ?, ?, ?, ?)",
            [
                investigation.investigation_id,
                investigation.target_run_id,
                investigation.created_at_utc.isoformat(),
                investigation.finding_status.value,
                investigation.hypothesis,
                investigation.model_dump_json(),
            ],
        )

    def investigations(self, target_run_id: str | None = None) -> list[Investigation]:
        """Return the recorded investigations, optionally of one run, sorted by identifier."""
        sql = "SELECT record_json FROM investigations"
        parameters: list[Any] = []
        if target_run_id is not None:
            sql += " WHERE target_run_id = ?"
            parameters.append(target_run_id)
        rows = self._all(sql + " ORDER BY investigation_id", parameters)
        return [Investigation.model_validate_json(row[0]) for row in rows]

    def put_counterfactual_experiment(self, experiment: CounterfactualExperiment) -> None:
        """Record a counterfactual experiment, replacing an earlier one with the same id."""
        self._con.execute(
            "INSERT OR REPLACE INTO counterfactual_experiments VALUES (?, ?, ?, ?, ?, ?)",
            [
                experiment.experiment_id,
                experiment.investigation_id,
                experiment.original_run_id,
                experiment.counterfactual_run_id,
                experiment.created_at_utc.isoformat(),
                experiment.model_dump_json(),
            ],
        )

    def counterfactual_experiments(
        self, investigation_id: str | None = None
    ) -> list[CounterfactualExperiment]:
        """Return recorded counterfactual experiments, optionally of one investigation."""
        sql = "SELECT record_json FROM counterfactual_experiments"
        parameters: list[Any] = []
        if investigation_id is not None:
            sql += " WHERE investigation_id = ?"
            parameters.append(investigation_id)
        rows = self._all(sql + " ORDER BY experiment_id", parameters)
        return [CounterfactualExperiment.model_validate_json(row[0]) for row in rows]
