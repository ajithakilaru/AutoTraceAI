"""Public schemas of a blind diagnosis: ranked hypotheses and the model behind them.

A diagnosis names components of the vehicle under test, never a fault. Every entry is a
hypothesis: only counterfactual evidence can promote one (see ``FindingStatus``).
"""

from enum import StrEnum
from itertools import pairwise
from typing import Literal

from pydantic import Field, model_validator

from autotrace_ai.schemas.base import StrictModel
from autotrace_ai.schemas.dataset import FindingStatus


class Mechanism(StrEnum):
    """Candidate failure mechanisms: a malfunctioning component, or none."""

    BRAKE_ACTUATION = "brake_actuation"
    DISTANCE_SENSING = "distance_sensing"
    RELATIVE_SPEED_SENSING = "relative_speed_sensing"
    NO_COMPONENT = "no_component"
    """The scenario is beyond the controller although every component works."""


class DiagnosisMethod(StrEnum):
    """How hypotheses are ranked."""

    SUPERVISED = "supervised"
    """Classifier trained on the fault labels of development runs."""
    LABEL_FREE = "label_free"
    """Unusual feature values compared with passing development runs; uses no label."""


class RankedHypothesis(StrictModel):
    """One candidate mechanism of a failed run."""

    rank: int = Field(ge=1, description="Position in the ranking; 1 is the best candidate.")
    mechanism: Mechanism = Field(description="Candidate failure mechanism.")
    score: float = Field(
        ge=0.0,
        le=1.0,
        description="Score of the method; higher ranks first. Not a calibrated probability.",
    )
    status: Literal[FindingStatus.HYPOTHESIS] = Field(
        default=FindingStatus.HYPOTHESIS,
        description="Always a hypothesis: a diagnosis is correlational evidence only.",
    )


class Diagnosis(StrictModel):
    """Ranked candidate mechanisms of one failed run."""

    run_id: str = Field(min_length=1, description="Opaque run identifier.")
    method: DiagnosisMethod = Field(description="Method that ranked the hypotheses.")
    hypotheses: tuple[RankedHypothesis, ...] = Field(
        description="Every candidate mechanism once, best first."
    )

    @model_validator(mode="after")
    def _is_a_ranking(self) -> "Diagnosis":
        if [h.rank for h in self.hypotheses] != list(range(1, len(Mechanism) + 1)):
            raise ValueError("ranks must run from 1 to the number of mechanisms")
        if {h.mechanism for h in self.hypotheses} != set(Mechanism):
            raise ValueError("every mechanism must be ranked exactly once")
        if any(a.score < b.score for a, b in pairwise(self.hypotheses)):
            raise ValueError("scores must not increase with rank")
        return self


class DiagnosisSet(StrictModel):
    """The stored diagnoses of a dataset's failed runs."""

    schema_version: Literal[1] = Field(default=1, description="Schema version.")
    dataset: str = Field(min_length=1, description="Dataset whose failed runs were diagnosed.")
    method: DiagnosisMethod = Field(description="Method that ranked the hypotheses.")
    source_hash: str = Field(
        min_length=1, description="Hash of the model or of the baseline settings used."
    )
    diagnoses: tuple[Diagnosis, ...] = Field(description="One diagnosis per failed run.")


class DiagnosisModel(StrictModel):
    """A trained multinomial logistic regression as plain numbers.

    Input features are imputed with ``imputation_values``, extended with one missing-value
    indicator per entry of ``indicator_features``, standardised, and weighted.
    """

    schema_version: Literal[1] = Field(default=1, description="Schema version.")
    dataset: str = Field(min_length=1, description="Dataset the model was trained on.")
    feature_spec_hash: str = Field(
        min_length=1, description="Specification hash of the restricted feature set."
    )
    feature_names: tuple[str, ...] = Field(min_length=1, description="Input features, in order.")
    imputation_values: tuple[float, ...] = Field(
        description="Replacement of a missing value, per feature."
    )
    indicator_features: tuple[str, ...] = Field(
        description="Features whose absence is an input of its own."
    )
    means: tuple[float, ...] = Field(description="Mean of each input, indicators last.")
    scales: tuple[float, ...] = Field(description="Scale of each input, indicators last.")
    mechanisms: tuple[Mechanism, ...] = Field(description="Mechanism of each weight row.")
    weights: tuple[tuple[float, ...], ...] = Field(
        description="Weight of each standardised input, per mechanism."
    )
    intercepts: tuple[float, ...] = Field(description="Intercept per mechanism.")
    regularisation: float = Field(gt=0.0, description="Selected inverse penalty strength C.")
    training_run_ids_hash: str = Field(
        min_length=1, description="Hash of the development run identifiers trained on."
    )
    training_run_count: int = Field(ge=1, description="Number of runs trained on.")
    software_versions: dict[str, str] = Field(description="Package versions used for training.")

    @model_validator(mode="after")
    def _shapes_agree(self) -> "DiagnosisModel":
        inputs = len(self.feature_names) + len(self.indicator_features)
        if len(self.imputation_values) != len(self.feature_names):
            raise ValueError("imputation_values needs one value per feature")
        if not set(self.indicator_features) <= set(self.feature_names):
            raise ValueError("indicator_features must be input features")
        if len(self.means) != inputs or len(self.scales) != inputs or min(self.scales) <= 0.0:
            raise ValueError("means and positive scales are needed for every input")
        if len(self.mechanisms) != len(Mechanism) or set(self.mechanisms) != set(Mechanism):
            raise ValueError("every mechanism needs exactly one weight row")
        if len(self.weights) != len(self.mechanisms) or any(
            len(row) != inputs for row in self.weights
        ):
            raise ValueError("weights needs one row per mechanism and one column per input")
        if len(self.intercepts) != len(self.mechanisms):
            raise ValueError("intercepts needs one value per mechanism")
        return self
