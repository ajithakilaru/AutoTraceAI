"""Fault configuration and experiment labels. Never visible to blind diagnosis.

The faults are synthetic research constructs: simple, parametric perturbations chosen
to create diagnosable failure mechanisms in simulation. They are not models of real
component failures and carry no field data.
"""

from enum import StrEnum
from typing import Final, Literal, Self

from pydantic import Field, model_validator

from autotrace_ai.hashing import canonical_json, sha256_hex
from autotrace_ai.schemas.base import MAX_SCENARIO_DURATION_S, RunId, Sha256Hex, StrictModel
from autotrace_ai.schemas.intervention import Intervention
from autotrace_ai.schemas.scenario import ScenarioConfig


class FaultType(StrEnum):
    """Nominal operation and the synthetic fault mechanisms that can be injected.

    Each has a short code: F00 nominal, F01 braking response delay, F02 distance
    observation bias, F03 relative velocity observation delay.
    """

    NOMINAL = "nominal"
    BRAKING_RESPONSE_DELAY = "braking_response_delay"
    DISTANCE_OBSERVATION_BIAS = "distance_observation_bias"
    RELATIVE_VELOCITY_OBSERVATION_DELAY = "relative_velocity_observation_delay"

    @property
    def code(self) -> str:
        """Short code of the mechanism, ``F00`` to ``F03``."""
        return FAULT_CODES[self]


FAULT_CODES: Final[dict[FaultType, str]] = {
    FaultType.NOMINAL: "F00",
    FaultType.BRAKING_RESPONSE_DELAY: "F01",
    FaultType.DISTANCE_OBSERVATION_BIAS: "F02",
    FaultType.RELATIVE_VELOCITY_OBSERVATION_DELAY: "F03",
}


_DELAY_FAULTS = frozenset(
    {FaultType.BRAKING_RESPONSE_DELAY, FaultType.RELATIVE_VELOCITY_OBSERVATION_DELAY}
)


class FaultConfig(StrictModel):
    """The fault injected into a run, or nominal operation.

    * ``braking_response_delay`` (F01): braking commands reach the vehicle ``delay_s`` late.
    * ``distance_observation_bias`` (F02): ``bias_m`` is added to the observed lead distance.
    * ``relative_velocity_observation_delay`` (F03): the observed relative speed is
      ``delay_s`` old.

    The severity is ``delay_s`` or ``bias_m``. Exact semantics, including buffer
    initialisation, are in ``docs/faults.md``.
    """

    fault_type: FaultType = Field(description="Mechanism to inject; 'nominal' for none.")
    activation_time_s: float = Field(
        default=0.0,
        ge=0.0,
        le=MAX_SCENARIO_DURATION_S,
        description="Simulation time from which the fault is active. 0 for nominal.",
    )
    delay_s: float | None = Field(
        default=None, gt=0.0, le=2.0, description="Delay, for the two delay faults only."
    )
    bias_m: float | None = Field(
        default=None,
        ge=-20.0,
        le=20.0,
        description="Offset added to the observed distance, for the bias fault only. "
        "Positive makes the lead look farther away. Not zero.",
    )

    @model_validator(mode="after")
    def _check_parameters(self) -> Self:
        needs_delay = self.fault_type in _DELAY_FAULTS
        needs_bias = self.fault_type is FaultType.DISTANCE_OBSERVATION_BIAS
        if needs_delay != (self.delay_s is not None):
            raise ValueError(
                f"delay_s is {'required' if needs_delay else 'not allowed'} "
                f"for {self.fault_type.value}"
            )
        if needs_bias != (self.bias_m is not None):
            raise ValueError(
                f"bias_m is {'required' if needs_bias else 'not allowed'} "
                f"for {self.fault_type.value}"
            )
        if self.bias_m == 0.0:
            raise ValueError("bias_m must not be zero")
        if self.fault_type is FaultType.NOMINAL and self.activation_time_s != 0.0:
            raise ValueError("activation_time_s must be 0 for nominal operation")
        return self


class ExperimentSpec(StrictModel):
    """A scenario together with the fault to inject: the full, private recipe of a run."""

    scenario: ScenarioConfig = Field(description="The public scenario.")
    fault: FaultConfig = Field(description="The hidden fault.")

    @model_validator(mode="after")
    def _check_activation(self) -> Self:
        if self.fault.activation_time_s >= self.scenario.simulation.duration_s:
            raise ValueError("fault activation_time_s must be before the scenario ends")
        return self

    def experiment_hash(self) -> str:
        """Return the deterministic SHA-256 identifier of scenario plus fault.

        This value is private. It differs between a nominal and a faulty run of the
        same scenario, so publishing it would reveal that a fault is present.
        """
        return sha256_hex(f"{self.scenario.scenario_hash()}:{canonical_json(self.fault)}")


class ExperimentGroundTruth(StrictModel):
    """The hidden label of a run, used only to score a finished diagnosis."""

    schema_version: Literal[1] = Field(default=1, description="Schema version.")
    run_id: RunId = Field(description="Run the label belongs to.")
    scenario_hash: Sha256Hex = Field(description="Hash of the scenario that was run.")
    experiment_hash: Sha256Hex = Field(description="Hash of scenario plus fault.")
    fault: FaultConfig = Field(description="The fault that was configured.")
    intervention: Intervention = Field(
        default_factory=Intervention,
        description="Components forced to nominal behaviour in this run. A configured "
        "fault on a restored component was not active.",
    )
