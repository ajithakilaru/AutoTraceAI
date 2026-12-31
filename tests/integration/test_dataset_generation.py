"""End-to-end tests of dataset generation: storage, resume, duplicates, partitions, summary.

The tiny recipe below runs 18 short simulations (3 scenario types x 2 base scenarios x
1 variant x nominal, faulty and restored run). One store is generated per test module
and shared by the read-only tests.
"""

from collections import defaultdict
from pathlib import Path
from typing import Any

import pytest

from autotrace_ai.datasets.runner import (
    PUBLIC_INTERVENTION,
    DatasetConflictError,
    PlanTooLargeError,
    generate_dataset,
)
from autotrace_ai.datasets.summary import format_summary, summarize
from autotrace_ai.datasets.validation import validate_dataset
from autotrace_ai.ground_truth.dataset import DatasetConfig, FaultSampling, PlanStatus, RunRole
from autotrace_ai.ground_truth.faults import FaultType
from autotrace_ai.schemas.dataset import PartitionName
from autotrace_ai.schemas.io import load_json
from autotrace_ai.schemas.safety import SafetyEvaluationConfig
from autotrace_ai.schemas.scenario import ControllerParameters, ScenarioConfig
from autotrace_ai.simulation.errors import SimulationError
from autotrace_ai.simulation.highway_env_backend import HighwayEnvBackend
from autotrace_ai.storage import private as private_module
from autotrace_ai.storage.private import GroundTruthStore
from autotrace_ai.storage.public import PublicStore, StoreSettingsError
from tests.conftest import REPO_ROOT

CONTROLLER = load_json(
    REPO_ROOT / "configs" / "controllers" / "v1_clean.json", ControllerParameters
)


def _config(**changes: Any) -> DatasetConfig:
    values: dict[str, Any] = {
        "name": "tiny",
        "seed": 2024,
        "controller": CONTROLLER,
        "base_scenarios_per_type": 2,
        "variants_per_base": 1,
        "faults": FaultSampling(faults_per_variant=1, restoration_runs=True),
        "development_percent": 50,
        "validation_percent": 50,
        "evaluation_percent": 0,
    }
    return DatasetConfig(**(values | changes))


@pytest.fixture(scope="module")
def store(tmp_path_factory: pytest.TempPathFactory) -> Path:
    root = tmp_path_factory.mktemp("store")
    report = generate_dataset(root, _config(), HighwayEnvBackend)
    assert (report.executed, report.failed, report.pending) == (18, 0, 0)
    return root


def _digest(root: Path, dataset: str = "tiny") -> str | None:
    with GroundTruthStore(root, read_only=True) as private:
        return private.dataset_digest(dataset)


def test_the_generated_dataset_is_valid(store: Path) -> None:
    report = validate_dataset(store, "tiny", deep=True)
    assert report.problems == ()
    assert report.checked_runs == 18


def test_every_run_records_its_provenance(store: Path) -> None:
    with PublicStore(store, read_only=True) as public:
        for run_id in public.run_ids():
            row = public.run_row(run_id)
            assert row["execution_status"] == "completed"
            assert row["simulator_name"] == "highway-env"
            assert row["simulator_version"]
            assert row["controller_name"] == "v1_clean"
            assert len(row["controller_hash"]) == 64
            assert len(row["scenario_hash"]) == 64
            assert row["seed"] == public.load_scenario(row["scenario_hash"]).simulation.seed
            assert "highway-env" in row["dependency_versions_json"]


def test_restored_runs_reproduce_their_nominal_run(store: Path) -> None:
    with GroundTruthStore(store, read_only=True) as private:
        pairs = private.pairs("tiny")
        assert len(pairs) == 6
        for pair in pairs:
            assert pair.restored_run_id is not None
            nominal = private.trace_digest(pair.nominal_run_id)
            assert private.trace_digest(pair.restored_run_id) == nominal


def test_the_public_half_does_not_reveal_faults(store: Path) -> None:
    with PublicStore(store, read_only=True) as public:
        rows = public.connection.execute("SELECT DISTINCT intervention_json FROM runs").fetchall()
        assert rows == [(PUBLIC_INTERVENTION.model_dump_json(),)]
        text = " ".join(
            str(row)
            for table in ("runs", "scenarios", "base_scenarios", "datasets", "dataset_runs")
            for row in public.connection.execute(f"SELECT * FROM {table}").fetchall()
        )
    for fault_type in FaultType:
        if fault_type is not FaultType.NOMINAL:
            assert fault_type.value not in text
    # Fault parameters as JSON keys (``slow_down_delay_s`` is a scenario parameter).
    for word in ("restored", "faulty", '"bias_m"', '"delay_s"', 'restore_nominal":["'):
        assert word not in text


def test_partitions_group_runs_by_base_scenario(store: Path) -> None:
    with PublicStore(store, read_only=True) as public:
        manifest = public.load_manifest("tiny")
        partitions = public.partitions("tiny")
        members = public.dataset_runs("tiny")
    assert manifest.run_count == 18
    by_base: dict[str, set[PartitionName]] = defaultdict(set)
    for _, base_id, partition in members:
        by_base[base_id].add(partition)
        assert partitions[base_id] is partition
    assert all(len(names) == 1 for names in by_base.values())
    assert len(by_base) == 6
    contents = manifest.partitions
    assert len(contents[PartitionName.DEVELOPMENT].base_scenario_ids) == 3
    assert len(contents[PartitionName.VALIDATION].base_scenario_ids) == 3
    assert contents[PartitionName.EVALUATION].run_ids == ()
    with GroundTruthStore(store, read_only=True) as private:
        entries = private.plan("tiny")
    # A base scenario's nominal, faulty and restored runs all sit in its partition.
    for entry in entries:
        assert (entry.run_id, entry.base_scenario_id, partitions[entry.base_scenario_id]) in (
            members
        )


def test_generating_again_executes_nothing(store: Path) -> None:
    before = _digest(store)
    report = generate_dataset(store, _config(), HighwayEnvBackend)
    assert report.resumed
    assert (report.executed, report.pending) == (0, 0)
    assert _digest(store) == before


def test_another_recipe_under_the_same_name_is_refused(store: Path) -> None:
    with pytest.raises(DatasetConflictError, match="another recipe"):
        generate_dataset(store, _config(seed=1), HighwayEnvBackend)


def test_another_oracle_setting_is_refused(store: Path) -> None:
    stricter = SafetyEvaluationConfig(name="stricter", critical_ttc_s=2.0)
    with pytest.raises(StoreSettingsError):
        generate_dataset(store, _config(name="strict", oracle=stricter), HighwayEnvBackend)


def test_large_plans_need_consent(store: Path) -> None:
    large = _config(name="large", base_scenarios_per_type=100, variants_per_base=1)
    with pytest.raises(PlanTooLargeError, match="allow_large"):
        generate_dataset(store, large, HighwayEnvBackend)
    with GroundTruthStore(store, read_only=True) as private:
        assert private.dataset_names() == ["tiny"]


def test_stored_runs_are_reused_by_other_datasets(store: Path) -> None:
    report = generate_dataset(store, _config(name="tiny_copy"), HighwayEnvBackend)
    assert (report.reused_runs, report.executed) == (18, 0)
    assert validate_dataset(store, "tiny_copy").ok
    with GroundTruthStore(store, read_only=True) as private:
        assert {e.run_id for e in private.plan("tiny_copy")} == {
            e.run_id for e in private.plan("tiny")
        }
        assert private.dataset_digest("tiny_copy") == private.dataset_digest("tiny")
    with PublicStore(store, read_only=True) as public:
        assert len(public.run_ids()) == 18


def test_the_summary_counts_the_dataset(store: Path) -> None:
    summary = summarize(store, "tiny")
    assert (summary.planned, summary.completed, summary.pending) == (18, 18, 0)
    assert summary.failed_simulations == 0
    assert summary.by_role == {"nominal": 6, "faulty": 6, "restored": 6}
    assert summary.by_scenario_type == {"emergency_braking": 6, "cut_in": 6, "stop_and_go": 6}
    assert sum(summary.by_fault.values()) == 6
    assert sum(summary.verdicts.values()) == 18
    assert sum(summary.partition_runs.values()) == 18
    assert summary.partition_bases == {"development": 3, "validation": 3}
    assert len(summary.run_wall_times_s) == 18
    assert summary.run_file_bytes > 0
    text = format_summary(summary)
    assert "18 planned, 18 completed" in text
    assert "estimate 10,000" in text


def test_interrupted_generation_resumes_to_the_same_dataset(
    store: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # A first batch of four runs.
    report = generate_dataset(tmp_path, _config(), HighwayEnvBackend, max_runs=4)
    assert (report.executed, report.pending) == (4, 14)
    assert not validate_dataset(tmp_path, "tiny").ok
    # Then a crash after a run's files and public records were written, before its
    # ground-truth transaction committed.
    original = private_module.GroundTruthStore.put_run
    calls = {"count": 0}

    def crash(self: GroundTruthStore, **kwargs: Any) -> None:
        calls["count"] += 1
        if calls["count"] == 3:
            raise KeyboardInterrupt
        original(self, **kwargs)

    monkeypatch.setattr(private_module.GroundTruthStore, "put_run", crash)
    with pytest.raises(KeyboardInterrupt):
        generate_dataset(tmp_path, _config(), HighwayEnvBackend)
    monkeypatch.undo()
    problems = validate_dataset(tmp_path, "tiny").problems
    assert any("interrupted" in problem for problem in problems)
    with GroundTruthStore(tmp_path, read_only=True) as private:
        assert len(private.plan("tiny", status=PlanStatus.PENDING)) == 12
    # Resuming finishes the plan and gives the same dataset as an uninterrupted run.
    report = generate_dataset(tmp_path, _config(), HighwayEnvBackend)
    assert (report.resumed, report.executed, report.pending) == (True, 12, 0)
    assert validate_dataset(tmp_path, "tiny", deep=True).ok
    assert _digest(tmp_path) == _digest(store)
    with (
        GroundTruthStore(tmp_path, read_only=True) as a,
        GroundTruthStore(store, read_only=True) as b,
    ):
        assert [e.run_id for e in a.plan("tiny")] == [e.run_id for e in b.plan("tiny")]


class _FailingBackend(HighwayEnvBackend):
    """Fails every run of one scenario type."""

    def reset(self, scenario: ScenarioConfig) -> Any:
        if scenario.scenario_type.value == "cut_in":
            raise SimulationError("backend unavailable") from RuntimeError("simulated")
        return super().reset(scenario)


def test_failed_simulations_are_recorded_and_retried(tmp_path: Path) -> None:
    config = _config(faults=FaultSampling(faults_per_variant=1))
    report = generate_dataset(tmp_path, config, _FailingBackend)
    assert (report.executed, report.failed, report.pending) == (12, 4, 0)
    assert validate_dataset(tmp_path, "tiny").ok
    summary = summarize(tmp_path, "tiny")
    assert summary.failed_simulations == 4
    assert len(summary.invalid_runs) == 4
    with GroundTruthStore(tmp_path, read_only=True) as private:
        failed = private.plan("tiny", status=PlanStatus.FAILED)
        assert {e.role for e in failed} == {RunRole.NOMINAL, RunRole.FAULTY}
        evaluation = private.load_evaluation(failed[0].run_id)
        assert "backend unavailable" in evaluation.invalid_reasons[0]
    with PublicStore(tmp_path, read_only=True) as public:
        row = public.run_row(failed[0].run_id)
        assert (row["execution_status"], row["verdict"]) == ("simulation_failed", "invalid")
        assert public.load_signature(failed[0].run_id) is None
    # Failed runs are not retried unless asked.
    assert generate_dataset(tmp_path, config, HighwayEnvBackend).executed == 0
    report = generate_dataset(tmp_path, config, HighwayEnvBackend, retry_failed=True)
    assert (report.executed, report.failed) == (4, 0)
    assert validate_dataset(tmp_path, "tiny", deep=True).ok
    assert summarize(tmp_path, "tiny").failed_simulations == 0
