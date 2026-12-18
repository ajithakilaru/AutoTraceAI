"""Configuration of a generated dataset, including how faults are drawn. Private.

A :class:`DatasetConfig` is the full recipe of a dataset. Together with the software
versions it determines every run: the base scenarios, their variants, the injected
faults, the run identifiers and the partitions. It holds the fault sampling settings,
so it is ground truth; the public side sees only the
:class:`~autotrace_ai.schemas.dataset.DatasetManifest`.
"""

from enum import StrEnum
from typing import Literal, Self

from pydantic import Field, field_validator, model_validator

from autotrace_ai.ground_truth.faults import FaultType
from autotrace_ai.schemas.base import Sha256Hex, StrictModel
from autotrace_ai.schemas.dataset import DatasetName, SamplingMethod
from autotrace_ai.schemas.safety import RequirementSet, SafetyEvaluationConfig
from autotrace_ai.schemas.scenario import ControllerParameters, ScenarioType


class RunRole(StrEnum):
    """Role of a planned run within its scenario variant. Private: it names the faulty run."""

    NOMINAL = "nominal"
    FAULTY = "faulty"
    RESTORED = "restored"
    """The faulty experiment re-run with its faulty component restored to nominal."""


class PlanStatus(StrEnum):
    """Execution state of a planned run."""

    PENDING = "pending"
    COMPLETED = "completed"
    FAILED = "failed"
    """The simulator raised an error; the run is recorded as invalid."""


class FaultSampling(StrictModel):
    """How the faulty runs of each scenario variant are drawn.

    Each variant gets ``faults_per_variant`` faulty runs, each with a different fault
    type. Types rotate over the variants so that each type is used equally often when
    the number of variants per scenario type is a multiple of the number of types.
    Severities and activation times are drawn uniformly from the ranges below and
    rounded to 0.1 s or 0.1 m.
    """

    fault_types: tuple[FaultType, ...] = Field(
        default=(
            FaultType.BRAKING_RESPONSE_DELAY,
            FaultType.DISTANCE_OBSERVATION_BIAS,
            FaultType.RELATIVE_VELOCITY_OBSERVATION_DELAY,
        ),
        min_length=1,
        description="Fault types to inject, without nominal. Each at most once.",
    )
    faults_per_variant: int = Field(
        default=1, ge=1, le=3, description="Faulty runs per variant, each of another type."
    )
    min_brake_delay_s: float = Field(
        default=0.2, gt=0.0, le=2.0, description="Smallest F01 braking response delay."
    )
    max_brake_delay_s: float = Field(
        default=1.5, gt=0.0, le=2.0, description="Largest F01 braking response delay."
    )
    min_bias_magnitude_m: float = Field(
        default=2.0, ge=0.1, le=20.0, description="Smallest magnitude of the F02 distance bias."
    )
    max_bias_magnitude_m: float = Field(
        default=10.0, ge=0.1, le=20.0, description="Largest magnitude of the F02 distance bias."
    )
    positive_bias_percent: int = Field(
        default=75,
        ge=0,
        le=100,
        description="Chance, in percent, that an F02 bias is positive (lead looks farther "
        "away, the unsafe direction).",
    )
    min_relative_velocity_delay_s: float = Field(
        default=0.2, gt=0.0, le=2.0, description="Smallest F03 relative velocity delay."
    )
    max_relative_velocity_delay_s: float = Field(
        default=2.0, gt=0.0, le=2.0, description="Largest F03 relative velocity delay."
    )
    max_activation_time_s: float = Field(
        default=2.0,
        ge=0.0,
        le=10.0,
        description="Latest fault activation time; drawn uniformly from 0 to this.",
    )
    restoration_runs: bool = Field(
        default=False,
        description="Also run each faulty experiment with its faulty component restored to "
        "nominal, as a reference for counterfactual validation.",
    )

    @field_validator("fault_types")
    @classmethod
    def _real_faults(cls, value: tuple[FaultType, ...]) -> tuple[FaultType, ...]:
        if FaultType.NOMINAL in value:
            raise ValueError("fault_types lists injected faults; nominal runs are always made")
        if len(set(value)) != len(value):
            raise ValueError("each fault type may be listed once")
        return value

    @model_validator(mode="after")
    def _check_ranges(self) -> Self:
        pairs = (
            (self.min_brake_delay_s, self.max_brake_delay_s, "brake delay"),
            (self.min_bias_magnitude_m, self.max_bias_magnitude_m, "bias magnitude"),
            (
                self.min_relative_velocity_delay_s,
                self.max_relative_velocity_delay_s,
                "relative velocity delay",
            ),
        )
        for low, high, label in pairs:
            if low > high:
                raise ValueError(f"the {label} range is empty")
        if self.faults_per_variant > len(self.fault_types):
            raise ValueError("faults_per_variant cannot exceed the number of fault types")
        return self


class DatasetConfig(StrictModel):
    """The full, private recipe of a generated dataset."""

    schema_version: Literal[1] = Field(default=1, description="Schema version.")
    name: DatasetName = Field(description="Dataset name, unique within a store.")
    description: str = Field(default="", max_length=500, description="Free text.")
    seed: int = Field(
        ge=0,
        le=2**32 - 1,
        description="Master seed. Every random choice of the dataset comes from generators "
        "seeded from it. Keep it private for a held-out benchmark: with the seed and this "
        "configuration the fault of every run can be recomputed.",
    )
    controller: ControllerParameters = Field(
        description="Tuning of the controller under test, embedded in every scenario."
    )
    sampling_method: SamplingMethod = Field(
        default=SamplingMethod.LATIN_HYPERCUBE, description="How base scenarios are drawn."
    )
    scenario_types: tuple[ScenarioType, ...] = Field(
        default=tuple(ScenarioType), min_length=1, description="Scenario types to sample."
    )
    base_scenarios_per_type: int = Field(
        ge=1, le=1000, description="Base scenarios drawn per scenario type."
    )
    variants_per_base: int = Field(
        default=1,
        ge=1,
        le=20,
        description="Variants per base scenario. Variant 0 is the base itself; the others "
        "perturb every parameter and use their own seed.",
    )
    variant_jitter_percent: int = Field(
        default=5,
        ge=0,
        le=25,
        description="Largest perturbation of a variant's parameter, in percent of the "
        "parameter's range.",
    )
    faults: FaultSampling = Field(
        default_factory=FaultSampling, description="How faulty runs are drawn."
    )
    development_percent: int = Field(
        default=60, ge=0, le=100, description="Share of base scenarios for development."
    )
    validation_percent: int = Field(
        default=20, ge=0, le=100, description="Share of base scenarios for validation."
    )
    evaluation_percent: int = Field(
        default=20,
        ge=0,
        le=100,
        description="Share of base scenarios held out for the final evaluation.",
    )
    requirement_set: RequirementSet | None = Field(
        default=None,
        description="Requirements every run is judged against; null for each scenario's own.",
    )
    oracle: SafetyEvaluationConfig = Field(
        default_factory=SafetyEvaluationConfig, description="Safety oracle settings."
    )

    @field_validator("scenario_types")
    @classmethod
    def _unique_types(cls, value: tuple[ScenarioType, ...]) -> tuple[ScenarioType, ...]:
        if len(set(value)) != len(value):
            raise ValueError("each scenario type may be listed once")
        return value

    @model_validator(mode="after")
    def _check_percentages(self) -> Self:
        total = self.development_percent + self.validation_percent + self.evaluation_percent
        if total != 100:
            raise ValueError("the partition percentages must add up to 100")
        return self

    @property
    def runs_per_variant(self) -> int:
        """Planned runs per variant: one nominal run plus the faulty (and restored) runs."""
        per_fault = 2 if self.faults.restoration_runs else 1
        return 1 + self.faults.faults_per_variant * per_fault

    @property
    def planned_run_count(self) -> int:
        """Number of runs the plan contains before duplicates are removed."""
        bases = self.base_scenarios_per_type * len(self.scenario_types)
        return bases * self.variants_per_base * self.runs_per_variant


class DatasetGroundTruth(StrictModel):
    """The private record of a dataset: its recipe and a digest of its results."""

    schema_version: Literal[1] = Field(default=1, description="Schema version.")
    config: DatasetConfig = Field(description="The recipe.")
    config_hash: Sha256Hex = Field(description="Hash of the recipe.")
    planned_runs: int = Field(ge=0, description="Distinct runs in the plan.")
    completed_runs: int = Field(ge=0, description="Runs executed or re-used so far.")
    dataset_digest: Sha256Hex | None = Field(
        default=None,
        description="SHA-256 over every run's identifier, true-state trace digest and "
        "verdict, in run-identifier order. Null until every planned run has been executed. "
        "Two generations of one recipe with the same software give the same digest.",
    )
