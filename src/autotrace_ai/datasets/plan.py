"""The plan of a dataset: every run it needs, derived from the recipe alone.

:func:`build_plan` is a pure function of the :class:`~autotrace_ai.ground_truth.DatasetConfig`
and the installed software versions. It draws, from generators seeded with the
dataset seed:

1. the base scenarios of each scenario type (Latin hypercube or random sampling);
2. the variants of each base scenario (variant 0 is the base; the others perturb its
   parameters) and the seed of each variant;
3. the faults of each variant, rotating over the configured fault types;
4. the partition of each base scenario;
5. a shuffled execution order, so that the order in which runs are executed, and their
   timestamps, say nothing about which run of a variant is the nominal one.

Each variant gets one nominal run and ``faults_per_variant`` faulty runs (and, if
configured, each faulty run again with its faulty component restored). A nominal and a
faulty run of a variant form a *pair*: the same scenario object, the same seed.

Every run has a *run key*, the SHA-256 of everything that determines it: scenario hash
(which covers the seed and the controller), fault, intervention and software versions.
Two plan entries with the same key are the same run, and the plan keeps only one.
The *run identifier* is derived from the dataset seed and the run key; it is opaque
and does not reveal the fault without the seed.
"""

import json
from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any, Final

import numpy as np

from autotrace_ai import __version__
from autotrace_ai.datasets.partitions import assign_partitions
from autotrace_ai.faults.injector import FAULT_COMPONENT
from autotrace_ai.ground_truth.dataset import DatasetConfig, FaultSampling, RunRole
from autotrace_ai.ground_truth.faults import FaultConfig, FaultType
from autotrace_ai.hashing import canonical_json, sha256_hex
from autotrace_ai.scenarios.sampling import (
    SamplingResult,
    base_scenario,
    build_scenario,
    perturb,
    sample_parameters,
)
from autotrace_ai.schemas.dataset import BaseScenario, PartitionName
from autotrace_ai.schemas.intervention import Intervention
from autotrace_ai.schemas.scenario import ScenarioConfig
from autotrace_ai.storage.private import Pair, PlanEntry
from autotrace_ai.telemetry.metadata import dependency_versions

NOMINAL_FAULT: Final = FaultConfig(fault_type=FaultType.NOMINAL)

# Independent random streams, so that changing one choice does not shift the others.
_STREAM_SAMPLING: Final = 0
_STREAM_VARIANTS: Final = 1
_STREAM_FAULTS: Final = 2
_STREAM_PARTITIONS: Final = 3
_STREAM_ORDER: Final = 4


def stream(seed: int, *key: int) -> np.random.Generator:
    """Return the generator of one random stream of a dataset."""
    return np.random.default_rng(np.random.SeedSequence(entropy=seed, spawn_key=key))


RUN_KEY_PACKAGES: Final = ("gymnasium", "highway-env", "numpy")
"""Installed packages whose versions take part in every run key: those that produce
the simulated numbers. Plotting and validation libraries do not."""


def software_versions() -> dict[str, str]:
    """Return the versions that take part in every run key.

    These are the package's own version, the Python minor version and the versions of
    :data:`RUN_KEY_PACKAGES`. A run stored under other versions is not re-used.
    """
    installed = dependency_versions()
    python = ".".join(installed["python"].split(".")[:2])
    return {
        "autotrace-ai": __version__,
        "python": python,
        **{name: installed[name] for name in RUN_KEY_PACKAGES},
    }


def run_key(
    scenario_hash: str,
    fault: FaultConfig,
    intervention: Intervention,
    software: Mapping[str, str],
) -> str:
    """Return the duplicate key of a run: SHA-256 of all that determines it."""
    parts = {
        "scenario_hash": scenario_hash,
        "fault": canonical_json(fault),
        "intervention": canonical_json(intervention),
        "software": dict(sorted(software.items())),
    }
    return sha256_hex(json.dumps(parts, sort_keys=True, separators=(",", ":")))


def run_id_for(seed: int, key: str) -> str:
    """Return the opaque run identifier of a run key in a dataset with ``seed``."""
    return "r" + sha256_hex(f"autotrace-run-id|{seed}|{key}")[:20]


@dataclass(frozen=True)
class PlannedVariant:
    """One scenario variant of a base scenario."""

    base: BaseScenario
    variant_index: int
    parameters: dict[str, float]
    scenario: ScenarioConfig


@dataclass(frozen=True)
class DatasetPlan:
    """Everything a dataset needs, before execution.

    Attributes:
        config: The recipe.
        software: Versions that take part in every run key.
        sampling: Accepted and rejected points per scenario type.
        variants: Every scenario variant, in plan order.
        entries: Distinct planned runs, in plan order.
        pairs: Nominal and faulty (and restored) run of each fault slot.
        partitions: Partition of each base scenario.
        duplicates_removed: Plan entries dropped because their run key repeated.
    """

    config: DatasetConfig
    software: dict[str, str]
    sampling: tuple[SamplingResult, ...]
    variants: tuple[PlannedVariant, ...]
    entries: tuple[PlanEntry, ...]
    pairs: tuple[Pair, ...]
    partitions: dict[str, PartitionName]
    duplicates_removed: int

    @property
    def base_scenarios(self) -> tuple[BaseScenario, ...]:
        """The distinct base scenarios, in plan order."""
        seen: dict[str, BaseScenario] = {}
        for variant in self.variants:
            seen.setdefault(variant.base.base_scenario_id, variant.base)
        return tuple(seen.values())


def _tenth(value: float) -> float:
    return float(round(value, 1))


def _draw_fault(
    fault_type: FaultType, sampling: FaultSampling, rng: np.random.Generator
) -> FaultConfig:
    activation_time_s = _tenth(rng.uniform(0.0, sampling.max_activation_time_s))
    parameters: dict[str, Any] = {}
    if fault_type is FaultType.BRAKING_RESPONSE_DELAY:
        low, high = sampling.min_brake_delay_s, sampling.max_brake_delay_s
        parameters["delay_s"] = max(0.1, _tenth(rng.uniform(low, high)))
    elif fault_type is FaultType.RELATIVE_VELOCITY_OBSERVATION_DELAY:
        low, high = sampling.min_relative_velocity_delay_s, sampling.max_relative_velocity_delay_s
        parameters["delay_s"] = max(0.1, _tenth(rng.uniform(low, high)))
    elif fault_type is FaultType.DISTANCE_OBSERVATION_BIAS:
        magnitude = max(
            0.1,
            _tenth(rng.uniform(sampling.min_bias_magnitude_m, sampling.max_bias_magnitude_m)),
        )
        positive = rng.random() < sampling.positive_bias_percent / 100
        parameters["bias_m"] = magnitude if positive else -magnitude
    else:  # pragma: no cover - the config rejects nominal as a fault type
        raise ValueError(f"cannot draw a {fault_type.value} fault")
    return FaultConfig(fault_type=fault_type, activation_time_s=activation_time_s, **parameters)


def _variants(config: DatasetConfig) -> tuple[tuple[SamplingResult, ...], list[PlannedVariant]]:
    sampling: list[SamplingResult] = []
    variants: list[PlannedVariant] = []
    for type_index, scenario_type in enumerate(config.scenario_types):
        result = sample_parameters(
            scenario_type,
            config.base_scenarios_per_type,
            stream(config.seed, _STREAM_SAMPLING, type_index),
            config.controller,
            config.sampling_method,
        )
        sampling.append(result)
        rng = stream(config.seed, _STREAM_VARIANTS, type_index)
        for point in result.points:
            base = base_scenario(scenario_type, point, config.sampling_method)
            for variant_index in range(config.variants_per_base):
                parameters = (
                    dict(base.parameters)
                    if variant_index == 0
                    else perturb(
                        scenario_type,
                        base.parameters,
                        config.variant_jitter_percent,
                        rng,
                        config.controller,
                    )
                )
                seed = int(rng.integers(0, 2**31))
                scenario = build_scenario(
                    scenario_type,
                    parameters,
                    config.controller,
                    seed=seed,
                    name=f"{scenario_type.value}_{base.base_scenario_id}_v{variant_index}",
                )
                variants.append(PlannedVariant(base, variant_index, parameters, scenario))
    return tuple(sampling), variants


def build_plan(config: DatasetConfig, software: Mapping[str, str] | None = None) -> DatasetPlan:
    """Return the plan of ``config``.

    Args:
        config: The dataset recipe.
        software: Versions for the run keys; the installed versions if ``None``.

    Raises:
        ValueError: If a parameter space is too constrained to draw the base scenarios.
    """
    versions = dict(software if software is not None else software_versions())
    sampling, variants = _variants(config)
    faults = config.faults
    entries: list[PlanEntry] = []
    keys: dict[str, str] = {}
    pairs: list[Pair] = []
    duplicates = 0

    def add(
        variant: PlannedVariant, role: RunRole, fault: FaultConfig, restore: Intervention
    ) -> str:
        nonlocal duplicates
        scenario_hash = variant.scenario.scenario_hash()
        key = run_key(scenario_hash, fault, restore, versions)
        if key in keys:
            duplicates += 1
            return keys[key]
        run_id = run_id_for(config.seed, key)
        keys[key] = run_id
        entries.append(
            PlanEntry(
                plan_index=len(entries),
                execution_order=0,
                run_key=key,
                run_id=run_id,
                base_scenario_id=variant.base.base_scenario_id,
                variant_index=variant.variant_index,
                role=role,
                scenario_hash=scenario_hash,
                fault=fault,
                intervention=restore,
            )
        )
        return run_id

    slot_by_type: dict[str, int] = {}
    fault_rngs = {
        scenario_type: stream(config.seed, _STREAM_FAULTS, index)
        for index, scenario_type in enumerate(config.scenario_types)
    }
    types = faults.fault_types
    for variant in variants:
        scenario_type = variant.scenario.scenario_type
        nominal_id = add(variant, RunRole.NOMINAL, NOMINAL_FAULT, Intervention())
        slot = slot_by_type.get(scenario_type.value, 0)
        slot_by_type[scenario_type.value] = slot + 1
        for offset in range(faults.faults_per_variant):
            fault_type = types[(slot + offset) % len(types)]
            fault = _draw_fault(fault_type, faults, fault_rngs[scenario_type])
            faulty_id = add(variant, RunRole.FAULTY, fault, Intervention())
            restored_id = None
            if faults.restoration_runs:
                component = FAULT_COMPONENT[fault_type]
                restore = Intervention(restore_nominal=() if component is None else (component,))
                restored_id = add(variant, RunRole.RESTORED, fault, restore)
            pairs.append(Pair(len(pairs), nominal_id, faulty_id, restored_id))

    order = stream(config.seed, _STREAM_ORDER).permutation(len(entries))
    ordered = [
        PlanEntry(**{**entry.__dict__, "execution_order": int(position)})
        for entry, position in zip(entries, order, strict=True)
    ]
    percents = {
        PartitionName.DEVELOPMENT: config.development_percent,
        PartitionName.VALIDATION: config.validation_percent,
        PartitionName.EVALUATION: config.evaluation_percent,
    }
    bases = list({v.base.base_scenario_id: v.base for v in variants}.values())
    partitions = assign_partitions(bases, percents, stream(config.seed, _STREAM_PARTITIONS))
    return DatasetPlan(
        config=config,
        software=versions,
        sampling=sampling,
        variants=tuple(variants),
        entries=tuple(ordered),
        pairs=tuple(pairs),
        partitions=partitions,
        duplicates_removed=duplicates,
    )
