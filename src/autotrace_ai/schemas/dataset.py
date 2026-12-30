"""Public dataset records: base scenarios, partitions, manifests and investigations.

Everything here may be read by a blind diagnosis. A dataset groups runs, and every run
belongs to one *base scenario*: one sampled point in a scenario type's parameter
space. Variants of a base scenario (small parameter perturbations and other seeds) and
the nominal and faulty runs of each variant all share its identifier, and a whole base
scenario is always in one partition, so that near-identical runs cannot leak from
development data into evaluation data.

Which run of a base scenario is nominal and which fault it carries is ground truth and
is not recorded here.
"""

from enum import StrEnum
from typing import Annotated, Literal, Self

from pydantic import AwareDatetime, Field, StringConstraints, field_validator, model_validator

from autotrace_ai.schemas.base import RunId, Sha256Hex, StrictModel, unit_of
from autotrace_ai.schemas.intervention import (
    EnvironmentChange,
    ExperimentPurpose,
    Intervention,
)
from autotrace_ai.schemas.scenario import ScenarioType

BaseScenarioId = Annotated[str, StringConstraints(pattern=r"^[a-z]{2}_[0-9a-f]{12}$")]
"""Identifier of a base scenario: a scenario-type code and 12 hex digits of its hash."""

DatasetName = Annotated[str, StringConstraints(pattern=r"^[a-z][a-z0-9_]{0,63}$")]
"""Name of a dataset, unique within a store."""


class SamplingMethod(StrEnum):
    """How base scenarios are drawn from a parameter space."""

    LATIN_HYPERCUBE = "latin_hypercube"
    """Stratified: each parameter's range is cut into equal strata, one point per stratum."""
    RANDOM = "random"
    """Independent uniform draws."""


class PartitionName(StrEnum):
    """Partitions of a dataset, assigned per base scenario."""

    DEVELOPMENT = "development"
    VALIDATION = "validation"
    EVALUATION = "evaluation"
    """Held out: used only for the final evaluation of a diagnosis."""


class ExecutionStatus(StrEnum):
    """Whether the simulation of a run finished."""

    COMPLETED = "completed"
    SIMULATION_FAILED = "simulation_failed"
    """The simulator raised an error; the run has no telemetry and is judged invalid."""


class BaseScenario(StrictModel):
    """One sampled point of a scenario type's parameter space."""

    base_scenario_id: BaseScenarioId = Field(
        description="Type code and the first 12 hex digits of the hash of type and parameters."
    )
    scenario_type: ScenarioType = Field(description="Kind of scenario.")
    sampling_method: SamplingMethod = Field(description="How the point was drawn.")
    parameters: dict[str, float] = Field(
        min_length=1,
        description="Sampled parameter values, keyed by name. Every name ends in its unit "
        "suffix, for example initial_gap_m.",
    )

    @field_validator("parameters")
    @classmethod
    def _units_in_names(cls, value: dict[str, float]) -> dict[str, float]:
        for name in value:
            if unit_of(name) is None:
                raise ValueError(f"parameter {name!r} has no unit suffix")
        return dict(sorted(value.items()))


class PartitionContents(StrictModel):
    """The base scenarios and runs of one partition of a dataset."""

    base_scenario_ids: tuple[BaseScenarioId, ...] = Field(
        default=(), description="Base scenarios in the partition, sorted."
    )
    run_ids: tuple[RunId, ...] = Field(default=(), description="Runs in the partition, sorted.")


class DatasetManifest(StrictModel):
    """Public description of a dataset: what it contains and how it is partitioned.

    It contains nothing about faults: not which runs are nominal, not the fault
    sampling settings. Those are in the private dataset record.
    """

    schema_version: Literal[1] = Field(default=1, description="Schema version.")
    name: DatasetName = Field(description="Dataset name, unique within its store.")
    description: str = Field(default="", max_length=500, description="Free text.")
    created_at_utc: AwareDatetime = Field(description="When the dataset was registered.")
    autotrace_version: str = Field(min_length=1, max_length=64, description="Package version.")
    simulator_name: str = Field(min_length=1, max_length=64, description="Simulation backend.")
    simulator_version: str = Field(min_length=1, max_length=64, description="Backend version.")
    oracle_config_name: str = Field(
        min_length=1, max_length=32, description="Safety oracle settings the runs were judged by."
    )
    oracle_config_hash: Sha256Hex = Field(description="Hash of those settings.")
    requirement_set_name: str = Field(
        min_length=1,
        max_length=64,
        description="Requirement set the runs were judged against; 'scenario' for each "
        "scenario's own requirements.",
    )
    run_count: int = Field(ge=0, description="Number of runs in the dataset.")
    partitions: dict[PartitionName, PartitionContents] = Field(
        description="Contents of each partition."
    )

    @model_validator(mode="after")
    def _check_partitions(self) -> Self:
        seen_bases: set[str] = set()
        seen_runs: set[str] = set()
        for contents in self.partitions.values():
            bases, runs = set(contents.base_scenario_ids), set(contents.run_ids)
            if bases & seen_bases or runs & seen_runs:
                raise ValueError("a base scenario or run is in more than one partition")
            seen_bases |= bases
            seen_runs |= runs
        if len(seen_runs) != self.run_count:
            raise ValueError("run_count must equal the number of runs in the partitions")
        return self


class FindingStatus(StrEnum):
    """Status of a finding about a candidate failure mechanism."""

    HYPOTHESIS = "hypothesis"
    SUPPORTED_CONTRIBUTING_FACTOR = "supported_contributing_factor"
    NOT_SUPPORTED = "not_supported"
    INCONCLUSIVE = "inconclusive"


class Investigation(StrictModel):
    """A diagnosis of one failed run. Written by the blind side; filled in from Phase 8."""

    investigation_id: RunId = Field(description="Opaque identifier of the investigation.")
    target_run_id: RunId = Field(description="The failed run under investigation.")
    created_at_utc: AwareDatetime = Field(description="When the investigation was opened.")
    hypothesis: str = Field(
        min_length=1, max_length=500, description="Candidate failure mechanism, in words."
    )
    finding_status: FindingStatus = Field(
        default=FindingStatus.HYPOTHESIS,
        description="Hypothesis until counterfactual evidence promotes or rejects it.",
    )


class CounterfactualExperiment(StrictModel):
    """One simulation requested by an investigation, and exactly what it changed.

    A reproduction changes nothing. A component repair keeps the scenario, its seed and
    its traffic, and restores components. An environment change keeps the components.
    """

    experiment_id: RunId = Field(description="Opaque identifier of the experiment.")
    investigation_id: RunId = Field(description="Investigation that requested it.")
    original_run_id: RunId = Field(description="Run whose scenario and seed are re-used.")
    purpose: ExperimentPurpose = Field(
        default=ExperimentPurpose.COMPONENT_REPAIR, description="Why the run was requested."
    )
    hypothesis_id: str | None = Field(
        default=None, max_length=64, description="Hypothesis it tests. Null for a reproduction."
    )
    intervention: Intervention = Field(description="Components restored to nominal.")
    environment_change: EnvironmentChange | None = Field(
        default=None, description="Change of the scenario. Set exactly for environment changes."
    )
    reused_run: bool = Field(
        default=False,
        description="Whether an earlier run of the investigation with the same request was "
        "used instead of simulating again.",
    )
    counterfactual_run_id: RunId | None = Field(
        default=None, description="The resulting run. Null until it has been executed."
    )
    created_at_utc: AwareDatetime = Field(description="When the experiment was requested.")

    @model_validator(mode="after")
    def _changes_one_side_only(self) -> Self:
        environment = self.purpose is ExperimentPurpose.ENVIRONMENT_CHANGE
        repair = self.purpose is ExperimentPurpose.COMPONENT_REPAIR
        if environment != (self.environment_change is not None):
            raise ValueError("environment_change must be set exactly for environment changes")
        if repair != bool(self.intervention.restore_nominal):
            raise ValueError("components must be restored exactly in component repairs")
        return self
