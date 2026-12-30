"""Hidden record of a scenario minimization, for the operator only."""

from typing import Literal

from pydantic import Field

from autotrace_ai.ground_truth.evaluation import SafetyEvaluation
from autotrace_ai.ground_truth.investigation import HiddenSetup
from autotrace_ai.schemas.base import RunId, StrictModel


class MinimizationGroundTruth(StrictModel):
    """What was hidden during a minimization: the defect and the true safety metrics."""

    schema_version: Literal[1] = Field(default=1, description="Schema version.")
    minimization_id: RunId = Field(description="The minimization.")
    setup: HiddenSetup = Field(
        description="The private recipe of the original run. Every candidate used its faults, "
        "restored components, requirements and oracle settings unchanged."
    )
    evaluations: tuple[SafetyEvaluation, ...] = Field(
        min_length=1,
        description="The oracle's evaluation of the original run and then of every derived run.",
    )
