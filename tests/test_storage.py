"""Tests for the experiment store: persistence, retrieval and the public/private split."""

import functools
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path

import duckdb
import pyarrow as pa
import pytest

from autotrace_ai.faults.experiment import run_experiment
from autotrace_ai.ground_truth import ExperimentGroundTruth, ExperimentSpec, FaultConfig, FaultType
from autotrace_ai.ground_truth.evaluation import SafetyEvaluation
from autotrace_ai.ground_truth.telemetry import TelemetryTable
from autotrace_ai.hashing import model_hash
from autotrace_ai.safety.evaluator import evaluate_run
from autotrace_ai.safety.signature import failure_signature
from autotrace_ai.schemas import (
    CounterfactualExperiment,
    FailureSignature,
    FindingStatus,
    Investigation,
    SafetyEvaluationConfig,
    ScenarioConfig,
    SimulationResult,
    Verdict,
    load_json,
    load_scenario,
)
from autotrace_ai.schemas.dataset import ExecutionStatus
from autotrace_ai.schemas.intervention import Component, Intervention
from autotrace_ai.simulation.highway_env_backend import HighwayEnvBackend
from autotrace_ai.simulation.runner import RunOutcome
from autotrace_ai.storage.catalog import CATALOG_BLOCK_SIZE
from autotrace_ai.storage.layout import StoreLayout
from autotrace_ai.storage.parquet import read_rows, row_count, write_rows
from autotrace_ai.storage.private import GroundTruthStore
from autotrace_ai.storage.public import PublicRun, PublicStore, StoreSettingsError
from autotrace_ai.telemetry.metadata import experiment_metadata, simulation_result
from tests.conftest import FAULT_DIR, SCENARIO_DIR

FIXED_START = datetime(2026, 1, 1, tzinfo=UTC)


@dataclass(frozen=True)
class StoredRun:
    """A judged run, ready to store."""

    scenario: ScenarioConfig
    fault: FaultConfig
    label: ExperimentGroundTruth
    outcome: RunOutcome
    result: SimulationResult
    table: TelemetryTable | None
    evaluation: SafetyEvaluation
    signature: FailureSignature | None


@functools.cache
def _run(scenario_name: str, fault_name: str, run_id: str) -> StoredRun:
    scenario = load_scenario(SCENARIO_DIR / f"{scenario_name}.json")
    fault = load_json(FAULT_DIR / f"{fault_name}.json", FaultConfig)
    with HighwayEnvBackend() as backend:
        run = run_experiment(ExperimentSpec(scenario=scenario, fault=fault), backend, run_id=run_id)
        metadata = experiment_metadata(
            scenario,
            run_id=run_id,
            backend_name=backend.name,
            backend_version=backend.version,
            created_at_utc=FIXED_START,
        )
    result = simulation_result(run.outcome, metadata)
    table, evaluation = evaluate_run(scenario, result, run.outcome.trace, run.outcome.signals)
    signature = None if table is None else failure_signature(evaluation, table, result)
    return StoredRun(scenario, fault, run.label, run.outcome, result, table, evaluation, signature)


def _store(root: Path, run: StoredRun, run_key: str = "k" * 64) -> None:
    with PublicStore(root) as public, GroundTruthStore(root) as private:
        public.ensure_settings(SafetyEvaluationConfig(), None)
        public.put_scenario(run.scenario)
        path = public.write_telemetry(run.result)
        public.put_run(
            PublicRun(
                metadata=run.result.metadata,
                scenario=run.scenario,
                intervention=Intervention(),
                execution_status=ExecutionStatus.COMPLETED,
                verdict=run.evaluation.verdict,
                result=run.result,
            ),
            path,
        )
        if run.signature is not None:
            public.put_signature(run.signature)
        paths = private.write_run_files(run.table, run.outcome.trace, run.outcome.signals)
        private.put_run(
            run_key=run_key,
            label=run.label,
            evaluation=run.evaluation,
            execution_status=ExecutionStatus.COMPLETED.value,
            trace_digest=run.outcome.trace_digest,
            sample_count=len(run.outcome.samples),
            table=run.table,
            paths=paths,
            wall_time_s=0.5,
        )


@pytest.fixture
def faulty() -> StoredRun:
    return _run("stop_and_go", "distance_observation_bias", "run-bias")


@pytest.fixture
def nominal() -> StoredRun:
    return _run("emergency_braking", "nominal", "run-nominal")


def test_public_records_round_trip(tmp_path: Path, faulty: StoredRun) -> None:
    _store(tmp_path, faulty)
    with PublicStore(tmp_path, read_only=True) as public:
        assert public.run_ids() == ["run-bias"]
        assert public.load_result("run-bias") == faulty.result
        assert public.load_metadata("run-bias") == faulty.result.metadata
        assert public.load_scenario(faulty.scenario.scenario_hash()) == faulty.scenario
        assert public.load_signature("run-bias") == faulty.signature
        row = public.run_row("run-bias")
        assert row["execution_status"] == "completed"
        assert row["verdict"] == faulty.evaluation.verdict.value
        assert row["seed"] == faulty.scenario.simulation.seed
        assert row["controller_name"] == "v1_clean"
        assert row["simulator_name"] == "highway-env"
        assert row["scenario_hash"] == faulty.scenario.scenario_hash()


def test_ground_truth_records_round_trip(tmp_path: Path, faulty: StoredRun) -> None:
    _store(tmp_path, faulty)
    with GroundTruthStore(tmp_path, read_only=True) as private:
        assert private.load_label("run-bias") == faulty.label
        assert private.load_evaluation("run-bias") == faulty.evaluation
        assert private.load_signals("run-bias") == faulty.outcome.signals
        trace = private.load_trace("run-bias")
        assert trace == faulty.outcome.trace
        assert model_hash(trace, exclude={"run_id"}) == faulty.outcome.trace_digest
        assert private.trace_digest("run-bias") == faulty.outcome.trace_digest
        assert faulty.table is not None
        stored = private.load_telemetry_table("run-bias", faulty.scenario.scenario_hash())
        assert stored == faulty.table
        assert private.run_ids_by_key(["k" * 64, "x" * 64]) == {"k" * 64: "run-bias"}
        assert private.record("run-bias")["sample_count"] == len(faulty.outcome.samples)


def test_storing_a_run_again_replaces_it(tmp_path: Path, faulty: StoredRun) -> None:
    _store(tmp_path, faulty)
    _store(tmp_path, faulty)
    with PublicStore(tmp_path, read_only=True) as public:
        assert public.run_ids() == ["run-bias"]
    with GroundTruthStore(tmp_path, read_only=True) as private:
        assert private.load_label("run-bias") == faulty.label


def test_unknown_records_raise_key_error(tmp_path: Path, faulty: StoredRun) -> None:
    _store(tmp_path, faulty)
    with PublicStore(tmp_path, read_only=True) as public:
        with pytest.raises(KeyError):
            public.run_row("missing")
        with pytest.raises(KeyError):
            public.load_scenario("0" * 64)
        assert public.load_signature("missing") is None
    with GroundTruthStore(tmp_path, read_only=True) as private:
        with pytest.raises(KeyError):
            private.load_label("missing")
        with pytest.raises(KeyError):
            private.load_trace("missing")


def test_public_and_private_halves_are_separate(tmp_path: Path, faulty: StoredRun) -> None:
    _store(tmp_path, faulty)
    layout = StoreLayout(tmp_path)
    public_files = {p.relative_to(layout.public_dir) for p in layout.public_dir.rglob("*.*")}
    assert public_files == {Path("catalog.duckdb"), Path("telemetry/run-bias.parquet")}
    private_files = {p.name for p in layout.private_dir.rglob("*.parquet")}
    assert private_files == {"run-bias.parquet"}
    assert len(list(layout.private_dir.rglob("*.parquet"))) == 3
    # No value in any public table names the injected fault or its configuration.
    with PublicStore(tmp_path, read_only=True) as public:
        text = " ".join(
            str(row)
            for table in ("runs", "scenarios", "failure_signatures", "store_info")
            for row in public.connection.execute(f"SELECT * FROM {table}").fetchall()
        )
    assert FaultType.DISTANCE_OBSERVATION_BIAS.value not in text
    assert "bias_m" not in text
    public_columns = read_rows(layout.resolve(layout.public_telemetry("run-bias")))[0].keys()
    assert not [column for column in public_columns if "fault" in column or "true" in column]


def test_query_telemetry_reads_several_runs(
    tmp_path: Path, faulty: StoredRun, nominal: StoredRun
) -> None:
    _store(tmp_path, faulty, "a" * 64)
    _store(tmp_path, nominal, "b" * 64)
    with PublicStore(tmp_path, read_only=True) as public:
        rows = public.query_telemetry(
            "SELECT run_id, count(*), min(ego__speed_mps) FROM telemetry GROUP BY run_id "
            "ORDER BY run_id"
        )
        assert [(run_id, count) for run_id, count, _ in rows] == [
            ("run-bias", len(faulty.result.samples)),
            ("run-nominal", len(nominal.result.samples)),
        ]
        assert rows[0][2] == min(s.ego.speed_mps for s in faulty.result.samples)
        one = public.query_telemetry("SELECT count(*) FROM telemetry", ["run-nominal"])
        assert one == [(len(nominal.result.samples),)]


def test_a_store_keeps_one_oracle_setting(tmp_path: Path) -> None:
    with PublicStore(tmp_path) as public:
        public.ensure_settings(SafetyEvaluationConfig(), None)
        public.ensure_settings(SafetyEvaluationConfig(), None)
        other = SafetyEvaluationConfig(name="stricter", critical_ttc_s=2.0)
        with pytest.raises(StoreSettingsError, match="oracle_config_hash"):
            public.ensure_settings(other, None)
        assert public.settings()["oracle_config_name"] == "eval_v1"


def test_read_only_stores_refuse_writes(tmp_path: Path) -> None:
    with pytest.raises(FileNotFoundError):
        PublicStore(tmp_path / "missing", read_only=True)
    PublicStore(tmp_path).close()
    with PublicStore(tmp_path, read_only=True) as public, pytest.raises(duckdb.Error):
        public.ensure_settings(SafetyEvaluationConfig(), None)


def test_catalogs_use_small_blocks(tmp_path: Path) -> None:
    PublicStore(tmp_path).close()
    GroundTruthStore(tmp_path).close()
    layout = StoreLayout(tmp_path)
    for path in (layout.public_catalog, layout.private_catalog):
        assert path.stat().st_size < 64 * CATALOG_BLOCK_SIZE


def test_investigations_and_counterfactual_experiments_round_trip(tmp_path: Path) -> None:
    investigation = Investigation(
        investigation_id="inv-1",
        target_run_id="run-a",
        created_at_utc=FIXED_START,
        hypothesis="The ego braked late because the measured gap was too large.",
        finding_status=FindingStatus.HYPOTHESIS,
    )
    experiment = CounterfactualExperiment(
        experiment_id="cf-1",
        investigation_id="inv-1",
        original_run_id="run-a",
        intervention=Intervention(restore_nominal=(Component.DISTANCE_SENSING,)),
        created_at_utc=FIXED_START,
    )
    with PublicStore(tmp_path) as public:
        public.put_investigation(investigation)
        public.put_counterfactual_experiment(experiment)
        public.put_investigation(
            investigation.model_copy(update={"investigation_id": "inv-2", "target_run_id": "b"})
        )
        done = experiment.model_copy(update={"counterfactual_run_id": "run-cf"})
        public.put_counterfactual_experiment(done)
    with PublicStore(tmp_path, read_only=True) as public:
        assert public.investigations("run-a") == [investigation]
        assert len(public.investigations()) == 2
        assert public.counterfactual_experiments("inv-1") == [done]


def test_parquet_writes_replace_files_atomically(tmp_path: Path) -> None:
    path = tmp_path / "nested" / "file.parquet"
    schema = pa.schema(
        [pa.field("run_id", pa.string(), nullable=False), pa.field("x_m", pa.float64())]
    )
    write_rows(path, [{"run_id": "r", "x_m": 1.0}], schema)
    write_rows(path, [{"run_id": "r", "x_m": 1.0}, {"run_id": "s", "x_m": None}], schema)
    assert row_count(path) == 2
    assert read_rows(path)[1] == {"run_id": "s", "x_m": None}
    assert [p.name for p in path.parent.iterdir()] == ["file.parquet"]
    with pytest.raises(pa.ArrowInvalid):
        write_rows(path, [{"run_id": None, "x_m": 1.0}], schema)
    # A failed write leaves the previous file in place.
    assert row_count(path) == 2


def test_a_failed_simulation_is_recorded_as_invalid(tmp_path: Path, nominal: StoredRun) -> None:
    with PublicStore(tmp_path) as public:
        public.put_scenario(nominal.scenario)
        public.put_run(
            PublicRun(
                metadata=nominal.result.metadata,
                scenario=nominal.scenario,
                intervention=Intervention(),
                execution_status=ExecutionStatus.SIMULATION_FAILED,
                verdict=Verdict.INVALID,
                error="simulation failed: boom",
            ),
            None,
        )
        assert public.load_result("run-nominal") is None
        row = public.run_row("run-nominal")
        assert (row["execution_status"], row["verdict"], row["sample_count"]) == (
            "simulation_failed",
            "invalid",
            0,
        )
        assert row["error"] == "simulation failed: boom"
