"""Hidden records of a counterfactual investigation, for the operator only."""

from typing import Literal, Self

from pydantic import Field, model_validator

from autotrace_ai.ground_truth.evaluation import SafetyEvaluation
from autotrace_ai.ground_truth.faults import FaultConfig, FaultType
from autotrace_ai.schemas.base import RunId, StrictModel
from autotrace_ai.schemas.intervention import Intervention
from autotrace_ai.schemas.safety import RequirementSet, SafetyEvaluationConfig
from autotrace_ai.schemas.scenario import ScenarioConfig
from autotrace_ai.schemas.system import SystemVersion


class HiddenSetup(StrictModel):
    """The private recipe of the run under investigation."""

    schema_version: Literal[1] = Field(default=1, description="Schema version.")
    scenario: ScenarioConfig = Field(description="The public scenario.")
    faults: tuple[FaultConfig, ...] = Field(
        min_length=1, max_length=3, description="Injected faults, one per component at most."
    )
    intervention: Intervention = Field(
        default_factory=Intervention,
        description="Components that were already restored in the original run.",
    )
    requirement_set: RequirementSet | None = Field(
        default=None, description="Requirements judged. Null for the scenario's own."
    )
    oracle: SafetyEvaluationConfig = Field(
        default_factory=SafetyEvaluationConfig, description="Settings of the safety oracle."
    )

    system: SystemVersion | None = Field(
        default=None,
        description="Version of the driving software. Null for the basic pipeline.",
    )

    @model_validator(mode="after")
    def _check_faults(self) -> Self:
        types = [fault.fault_type for fault in self.faults]
        if len(set(types)) != len(types):
            raise ValueError("each fault type may be injected at most once")
        if len(types) > 1 and FaultType.NOMINAL in types:
            raise ValueError("nominal operation cannot be combined with a fault")
        duration_s = self.scenario.simulation.duration_s
        if any(fault.activation_time_s >= duration_s for fault in self.faults):
            raise ValueError("fault activation_time_s must be before the scenario ends")
        return self


class InvestigationGroundTruth(StrictModel):
    """What was hidden during an investigation: the setup and the true safety metrics."""

    schema_version: Literal[1] = Field(default=1, description="Schema version.")
    investigation_id: RunId = Field(description="The investigation.")
    setup: HiddenSetup = Field(description="The private recipe of the original run.")
    evaluations: tuple[SafetyEvaluation, ...] = Field(
        min_length=1,
        description="The oracle's evaluation of the original run and then of every derived run.",
    )
