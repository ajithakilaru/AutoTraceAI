"""Public schemas of regression tests: case definitions, comparisons and suite reports.

The outcome of a comparison follows from its two runs by :func:`classify`, a pure function.
The models apply it again on every load, so a stored outcome that does not follow is
rejected.

A simulated safety failure is data here, not an error of the software. A failure case is
*supposed* to fail with the defective version; whether the suite is satisfied is a separate
question, answered by :attr:`RegressionComparison.accepted`.
"""

from collections.abc import Sequence
from enum import StrEnum
from typing import Literal, Self

from pydantic import AwareDatetime, Field, model_validator

from autotrace_ai.schemas.base import RunId, Sha256Hex, StrictModel
from autotrace_ai.schemas.failure import FailureSignature
from autotrace_ai.schemas.investigation import RunSummary
from autotrace_ai.schemas.safety import RequirementId, Verdict
from autotrace_ai.schemas.scenario import ScenarioConfig
from autotrace_ai.schemas.system import SystemVersion


class RegressionCaseKind(StrEnum):
    """What a case guards."""

    FAILURE = "failure"
    """A failure that was found once, and must stay fixed."""
    NOMINAL = "nominal"
    """A scenario that was passed once, and must still be passed."""


class RegressionOrigin(StrictModel):
    """Where a case comes from."""

    run_id: RunId = Field(description="Run whose behaviour is recorded in the case.")
    original_run_id: RunId | None = Field(
        default=None, description="The failed run before minimization. Null for nominal cases."
    )
    original_scenario_hash: Sha256Hex | None = Field(
        default=None, description="Scenario before minimization. Null for nominal cases."
    )
    minimization_id: RunId | None = Field(
        default=None, description="The minimization. Null for nominal cases."
    )


class RegressionCase(StrictModel):
    """A version-controlled regression test definition. It is complete in itself."""

    schema_version: Literal[1] = Field(default=1, description="Schema version of this file.")
    name: str = Field(pattern=r"^[a-z][a-z0-9_]{0,63}$", description="Name; also the file name.")
    description: str = Field(default="", max_length=500, description="What the case guards.")
    kind: RegressionCaseKind = Field(description="Failure or nominal case.")
    scenario: ScenarioConfig = Field(description="The scenario, controller tuning included.")
    scenario_hash: Sha256Hex = Field(description="Hash of the scenario, to detect any edit.")
    seed: int = Field(ge=0, le=2**32 - 1, description="Seed of the run, as in the scenario.")
    recorded_system: SystemVersion = Field(
        description="Version that showed the recorded behaviour: defective for a failure case."
    )
    relevant_requirement_ids: tuple[RequirementId, ...] = Field(
        min_length=1,
        description="Requirements the case is about: the violated ones for a failure case, all "
        "of the scenario's for a nominal case. Every requirement is always judged.",
    )
    expected_signature: FailureSignature | None = Field(
        description="Failure the recorded version must show. Null for a nominal case."
    )
    timing_tolerance_s: float = Field(
        default=0.5, ge=0.0, le=10.0, description="Accepted shift in time of the failure."
    )
    simulator_name: str = Field(min_length=1, max_length=64, description="Simulation backend.")
    simulator_version: str = Field(
        min_length=1, max_length=64, description="Its version. Another one is not comparable."
    )
    autotrace_version: str = Field(
        min_length=1, max_length=64, description="Package version that recorded the case."
    )
    origin: RegressionOrigin = Field(description="Where the case comes from.")

    @model_validator(mode="after")
    def _check_consistency(self) -> Self:
        if self.scenario_hash != self.scenario.scenario_hash():
            raise ValueError("scenario_hash does not match the scenario; export the case again")
        if self.seed != self.scenario.simulation.seed:
            raise ValueError("seed does not match the scenario")
        known = tuple(r.requirement_id for r in self.scenario.safety_requirements)
        signature = self.expected_signature
        if (self.kind is RegressionCaseKind.FAILURE) != (signature is not None):
            raise ValueError("a failure signature is needed exactly for a failure case")
        if signature is None:
            expected = known
        else:
            expected = signature.violated_requirement_ids
            if signature.scenario_hash != self.scenario_hash:
                raise ValueError("the expected signature belongs to another scenario")
            if not set(expected) <= set(known):
                raise ValueError("the scenario lacks a requirement of the expected signature")
        if self.relevant_requirement_ids != expected:
            raise ValueError(f"relevant_requirement_ids must be {', '.join(expected)}")
        return self


class RegressionOutcome(StrEnum):
    """Result of comparing a candidate version with a baseline version on one case."""

    FIXED_FAILURE = "fixed_failure"
    """The baseline fails, the candidate passes every requirement."""
    PERSISTENT_FAILURE = "persistent_failure"
    """Both fail, and the candidate violates nothing that the baseline satisfies."""
    NEW_REGRESSION = "new_regression"
    """The candidate violates a requirement that the baseline satisfies."""
    UNCHANGED_PASS = "unchanged_pass"
    """Both pass every requirement."""
    INVALID_COMPARISON = "invalid_comparison"
    """The two runs cannot be compared, or the recorded behaviour did not repeat."""


ACCEPTED_OUTCOMES = frozenset({RegressionOutcome.FIXED_FAILURE, RegressionOutcome.UNCHANGED_PASS})
"""Outcomes with which a candidate satisfies a case."""


def classify(
    baseline: RunSummary, candidate: RunSummary, problems: Sequence[str]
) -> RegressionOutcome:
    """Classify a comparison.

    Args:
        baseline: Run of the baseline version.
        candidate: Run of the candidate version on the same scenario.
        problems: Reasons why the runs cannot be compared, other than an invalid verdict.
    """
    if (
        problems
        or Verdict.INVALID in (baseline.verdict, candidate.verdict)
        or baseline.scenario_hash != candidate.scenario_hash
        or baseline.seed != candidate.seed
    ):
        return RegressionOutcome.INVALID_COMPARISON
    if candidate.verdict is Verdict.PASS:
        return (
            RegressionOutcome.UNCHANGED_PASS
            if baseline.verdict is Verdict.PASS
            else RegressionOutcome.FIXED_FAILURE
        )
    new = set(candidate.violated_requirement_ids) - set(baseline.violated_requirement_ids)
    return RegressionOutcome.NEW_REGRESSION if new else RegressionOutcome.PERSISTENT_FAILURE


class RegressionComparison(StrictModel):
    """One case, run with a baseline and a candidate version."""

    case_name: str = Field(min_length=1, max_length=64, description="The case.")
    case_kind: RegressionCaseKind = Field(description="Failure or nominal case.")
    scenario_hash: Sha256Hex = Field(description="Scenario that both versions ran.")
    relevant_requirement_ids: tuple[RequirementId, ...] = Field(
        min_length=1, description="Requirements the case is about."
    )
    baseline_system: SystemVersion = Field(description="Version compared against.")
    candidate_system: SystemVersion = Field(description="Version under test.")
    baseline: RunSummary = Field(description="Run of the baseline.")
    candidate: RunSummary = Field(description="Run of the candidate.")
    recorded_behaviour_repeated: bool | None = Field(
        description="Whether the baseline showed the recorded failure or pass. Null if the "
        "baseline is not the recorded version, so nothing was expected of it."
    )
    problems: tuple[str, ...] = Field(
        default=(), description="Why the runs cannot be compared, if so."
    )
    outcome: RegressionOutcome = Field(description="Follows from the two runs.")

    @property
    def accepted(self) -> bool:
        """Whether the candidate satisfies the case."""
        return self.outcome in ACCEPTED_OUTCOMES

    @model_validator(mode="after")
    def _check_outcome(self) -> Self:
        if self.recorded_behaviour_repeated is False and not self.problems:
            raise ValueError("a recorded behaviour that did not repeat is a problem")
        for run in (self.baseline, self.candidate):
            if run.scenario_hash not in (None, self.scenario_hash):
                raise ValueError(f"{run.run_id} is not a run of the case's scenario")
        expected = classify(self.baseline, self.candidate, self.problems)
        if self.outcome is not expected:
            raise ValueError(f"the runs show {expected.value}, not {self.outcome.value}")
        return self


class RegressionReport(StrictModel):
    """Structured result of running a regression suite."""

    schema_version: Literal[1] = Field(default=1, description="Schema version.")
    report_id: RunId = Field(description="Follows from the cases, versions and software.")
    created_at_utc: AwareDatetime = Field(description="When the suite was started.")
    simulator_name: str = Field(max_length=64, description="Simulation backend.")
    simulator_version: str = Field(max_length=64, description="Its version.")
    autotrace_version: str = Field(max_length=64, description="Package version.")
    simulations_used: int = Field(ge=1, description="Simulations run.")
    comparisons: tuple[RegressionComparison, ...] = Field(
        min_length=1, description="One comparison per case."
    )

    @property
    def accepted(self) -> bool:
        """Whether the candidate satisfies every case."""
        return all(comparison.accepted for comparison in self.comparisons)
