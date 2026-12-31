"""Tests for dataset recipes, plans, run keys and grouped partitions (no simulation)."""

from collections import Counter, defaultdict
from typing import Any

import numpy as np
import pytest
from pydantic import ValidationError

from autotrace_ai.datasets import plan as plan_module
from autotrace_ai.datasets.partitions import assign_partitions, partition_sizes
from autotrace_ai.datasets.plan import build_plan, run_id_for, run_key, software_versions
from autotrace_ai.faults.injector import FAULT_COMPONENT
from autotrace_ai.ground_truth.dataset import DatasetConfig, FaultSampling, RunRole
from autotrace_ai.ground_truth.faults import FaultConfig, FaultType
from autotrace_ai.schemas.dataset import BaseScenario, PartitionName, SamplingMethod
from autotrace_ai.schemas.intervention import Component, Intervention
from autotrace_ai.schemas.io import load_json
from autotrace_ai.schemas.scenario import ControllerParameters, ScenarioType
from tests.conftest import REPO_ROOT

CONTROLLER = load_json(
    REPO_ROOT / "configs" / "controllers" / "v1_clean.json", ControllerParameters
)
SOFTWARE = {"autotrace-ai": "test", "python": "3.11", "numpy": "1", "highway-env": "1"}


def _config(**changes: Any) -> DatasetConfig:
    values: dict[str, Any] = {
        "name": "plan_test",
        "seed": 42,
        "controller": CONTROLLER,
        "base_scenarios_per_type": 5,
        "variants_per_base": 2,
        "faults": FaultSampling(faults_per_variant=2, restoration_runs=True),
    }
    return DatasetConfig(**(values | changes))


def test_recipe_percentages_must_add_up_to_100() -> None:
    with pytest.raises(ValidationError, match="100"):
        _config(development_percent=70)


def test_recipe_refuses_nominal_as_a_fault_type() -> None:
    with pytest.raises(ValidationError):
        FaultSampling(fault_types=(FaultType.NOMINAL,))


def test_recipe_refuses_more_faults_per_variant_than_types() -> None:
    with pytest.raises(ValidationError):
        FaultSampling(fault_types=(FaultType.BRAKING_RESPONSE_DELAY,), faults_per_variant=2)


def test_recipe_refuses_an_empty_severity_range() -> None:
    with pytest.raises(ValidationError):
        FaultSampling(min_brake_delay_s=1.0, max_brake_delay_s=0.5)


@pytest.mark.parametrize("restoration", [False, True])
def test_planned_run_count_matches_the_plan(restoration: bool) -> None:
    config = _config(faults=FaultSampling(faults_per_variant=2, restoration_runs=restoration))
    plan = build_plan(config, SOFTWARE)
    assert len(plan.entries) == config.planned_run_count == 3 * 5 * 2 * (1 + 2 * (1 + restoration))
    assert plan.duplicates_removed == 0
    assert len(plan.variants) == 3 * 5 * 2
    assert len(plan.base_scenarios) == 15
    assert len(plan.pairs) == 3 * 5 * 2 * 2


def test_plan_is_reproducible_from_the_seed() -> None:
    first = build_plan(_config(), SOFTWARE)
    again = build_plan(_config(), SOFTWARE)
    assert first.entries == again.entries
    assert first.pairs == again.pairs
    assert first.partitions == again.partitions
    assert [v.scenario for v in first.variants] == [v.scenario for v in again.variants]


def test_another_seed_gives_another_plan() -> None:
    first = build_plan(_config(), SOFTWARE)
    other = build_plan(_config(seed=43), SOFTWARE)
    assert not {e.run_id for e in first.entries} & {e.run_id for e in other.entries}
    assert {b.base_scenario_id for b in first.base_scenarios} != {
        b.base_scenario_id for b in other.base_scenarios
    }


def test_the_name_does_not_change_the_plan() -> None:
    first = build_plan(_config(), SOFTWARE)
    renamed = build_plan(_config(name="renamed"), SOFTWARE)
    assert [e.run_id for e in first.entries] == [e.run_id for e in renamed.entries]


def test_software_versions_take_part_in_the_run_key() -> None:
    first = build_plan(_config(), SOFTWARE)
    upgraded = build_plan(_config(), SOFTWARE | {"highway-env": "2"})
    assert not {e.run_key for e in first.entries} & {e.run_key for e in upgraded.entries}


def test_installed_software_versions_are_the_simulation_relevant_ones() -> None:
    versions = software_versions()
    assert set(versions) == {"autotrace-ai", "python", "gymnasium", "highway-env", "numpy"}
    assert versions["python"].count(".") == 1


def test_run_keys_cover_scenario_fault_and_intervention() -> None:
    fault = FaultConfig(fault_type=FaultType.BRAKING_RESPONSE_DELAY, delay_s=0.5)
    key = run_key("a" * 64, fault, Intervention(), SOFTWARE)
    assert key == run_key("a" * 64, fault, Intervention(), dict(reversed(SOFTWARE.items())))
    assert key != run_key("b" * 64, fault, Intervention(), SOFTWARE)
    assert key != run_key(
        "a" * 64, fault.model_copy(update={"delay_s": 0.6}), Intervention(), SOFTWARE
    )
    restore = Intervention(restore_nominal=(Component.BRAKE_ACTUATION,))
    assert key != run_key("a" * 64, fault, restore, SOFTWARE)


def test_run_ids_are_opaque() -> None:
    plan = build_plan(_config(), SOFTWARE)
    for entry in plan.entries:
        assert entry.run_id == run_id_for(42, entry.run_key)
        assert len(entry.run_id) == 21
        assert entry.role.value not in entry.run_id
        assert entry.fault.fault_type.code.lower() not in entry.run_id.lower()


def test_execution_order_is_a_shuffle_of_the_plan() -> None:
    plan = build_plan(_config(), SOFTWARE)
    order = [e.execution_order for e in plan.entries]
    assert sorted(order) == list(range(len(plan.entries)))
    assert order != sorted(order)


def test_pairs_share_scenario_and_seed() -> None:
    plan = build_plan(_config(), SOFTWARE)
    by_id = {e.run_id: e for e in plan.entries}
    for pair in plan.pairs:
        nominal, faulty = by_id[pair.nominal_run_id], by_id[pair.faulty_run_id]
        assert pair.restored_run_id is not None
        restored = by_id[pair.restored_run_id]
        assert nominal.scenario_hash == faulty.scenario_hash == restored.scenario_hash
        assert nominal.role is RunRole.NOMINAL
        assert nominal.fault.fault_type is FaultType.NOMINAL
        assert faulty.role is RunRole.FAULTY
        assert faulty.fault.fault_type is not FaultType.NOMINAL
        assert faulty.intervention == Intervention()
        assert restored.role is RunRole.RESTORED
        assert restored.fault == faulty.fault
        assert restored.intervention.restore_nominal == (FAULT_COMPONENT[faulty.fault.fault_type],)


def test_fault_types_are_balanced_per_scenario_type() -> None:
    plan = build_plan(_config(faults=FaultSampling(faults_per_variant=1)), SOFTWARE)
    by_type: dict[ScenarioType, Counter[FaultType]] = defaultdict(Counter)
    scenario_type = {v.scenario.scenario_hash(): v.scenario.scenario_type for v in plan.variants}
    for entry in plan.entries:
        if entry.role is RunRole.FAULTY:
            by_type[scenario_type[entry.scenario_hash]][entry.fault.fault_type] += 1
    for counts in by_type.values():
        assert set(counts) == {
            FaultType.BRAKING_RESPONSE_DELAY,
            FaultType.DISTANCE_OBSERVATION_BIAS,
            FaultType.RELATIVE_VELOCITY_OBSERVATION_DELAY,
        }
        assert max(counts.values()) - min(counts.values()) <= 1


def test_fault_severities_lie_in_the_configured_ranges() -> None:
    sampling = FaultSampling(faults_per_variant=3)
    plan = build_plan(_config(faults=sampling), SOFTWARE)
    for entry in plan.entries:
        fault = entry.fault
        if fault.fault_type is FaultType.NOMINAL:
            continue
        assert 0.0 <= fault.activation_time_s <= sampling.max_activation_time_s
        if fault.fault_type is FaultType.BRAKING_RESPONSE_DELAY:
            assert fault.delay_s is not None
            assert sampling.min_brake_delay_s <= fault.delay_s <= sampling.max_brake_delay_s
        elif fault.fault_type is FaultType.DISTANCE_OBSERVATION_BIAS:
            assert fault.bias_m is not None
            magnitude = abs(fault.bias_m)
            assert sampling.min_bias_magnitude_m <= magnitude <= sampling.max_bias_magnitude_m
        else:
            assert fault.delay_s is not None
            low = sampling.min_relative_velocity_delay_s
            assert low <= fault.delay_s <= sampling.max_relative_velocity_delay_s


def test_repeated_run_keys_are_planned_once(monkeypatch: pytest.MonkeyPatch) -> None:
    same = FaultConfig(fault_type=FaultType.BRAKING_RESPONSE_DELAY, delay_s=0.5)
    monkeypatch.setattr(plan_module, "_draw_fault", lambda *_: same)
    config = _config(faults=FaultSampling(faults_per_variant=2))
    plan = build_plan(config, SOFTWARE)
    variants = 3 * 5 * 2
    assert plan.duplicates_removed == variants
    assert len(plan.entries) == config.planned_run_count - variants
    assert len({e.run_key for e in plan.entries}) == len(plan.entries)
    # Both fault slots of a variant point to the one planned faulty run.
    faulty = [pair.faulty_run_id for pair in plan.pairs]
    assert len(set(faulty)) == variants


def test_sampling_method_is_recorded_on_the_base_scenarios() -> None:
    plan = build_plan(_config(sampling_method=SamplingMethod.RANDOM), SOFTWARE)
    assert {b.sampling_method for b in plan.base_scenarios} == {SamplingMethod.RANDOM}


# Partitions.

PERCENTS = {
    PartitionName.DEVELOPMENT: 60,
    PartitionName.VALIDATION: 20,
    PartitionName.EVALUATION: 20,
}


@pytest.mark.parametrize(
    ("count", "expected"),
    [
        (10, (6, 2, 2)),
        (6, (4, 1, 1)),
        (4, (2, 1, 1)),
        (3, (1, 1, 1)),
        (2, (1, 1, 0)),
        (1, (1, 0, 0)),
        (0, (0, 0, 0)),
    ],
)
def test_partition_sizes_use_the_largest_remainder(count: int, expected: tuple[int, ...]) -> None:
    sizes = partition_sizes(count, PERCENTS)
    assert tuple(sizes[name] for name in PartitionName) == expected
    assert sum(sizes.values()) == count


def test_partition_sizes_leave_a_zero_share_empty() -> None:
    percents = PERCENTS | {PartitionName.DEVELOPMENT: 80, PartitionName.EVALUATION: 0}
    assert partition_sizes(3, percents) == {
        PartitionName.DEVELOPMENT: 2,
        PartitionName.VALIDATION: 1,
        PartitionName.EVALUATION: 0,
    }


def test_partition_sizes_need_100_percent() -> None:
    with pytest.raises(ValueError, match="100"):
        partition_sizes(5, PERCENTS | {PartitionName.EVALUATION: 10})


def _bases(count: int, scenario_type: ScenarioType) -> list[BaseScenario]:
    return [
        BaseScenario(
            base_scenario_id=f"{scenario_type.value[:2]}_{index:012x}",
            scenario_type=scenario_type,
            sampling_method=SamplingMethod.RANDOM,
            parameters={"gap_m": float(index)},
        )
        for index in range(count)
    ]


def test_partitions_are_stratified_by_scenario_type() -> None:
    bases = _bases(10, ScenarioType.CUT_IN) + _bases(5, ScenarioType.EMERGENCY_BRAKING)
    assignment = assign_partitions(bases, PERCENTS, np.random.default_rng(0))
    assert set(assignment) == {b.base_scenario_id for b in bases}
    for scenario_type, expected in ((ScenarioType.CUT_IN, 10), (ScenarioType.EMERGENCY_BRAKING, 5)):
        names = Counter(
            assignment[b.base_scenario_id] for b in bases if b.scenario_type is scenario_type
        )
        assert names == Counter({n: s for n, s in partition_sizes(expected, PERCENTS).items() if s})


def test_partitions_refuse_repeated_base_scenarios() -> None:
    bases = _bases(2, ScenarioType.CUT_IN)
    with pytest.raises(ValueError, match="unique"):
        assign_partitions([*bases, bases[0]], PERCENTS, np.random.default_rng(0))


def test_every_run_of_a_base_scenario_shares_its_partition() -> None:
    plan = build_plan(_config(), SOFTWARE)
    by_base: dict[str, set[str]] = defaultdict(set)
    for entry in plan.entries:
        by_base[entry.base_scenario_id].add(entry.scenario_hash)
        assert entry.base_scenario_id in plan.partitions
    # Two variants (scenario hashes, hence seeds) per base, nominal and faulty runs alike.
    assert all(len(hashes) == 2 for hashes in by_base.values())
    counts = Counter(plan.partitions.values())
    assert counts == {
        PartitionName.DEVELOPMENT: 9,
        PartitionName.VALIDATION: 3,
        PartitionName.EVALUATION: 3,
    }
