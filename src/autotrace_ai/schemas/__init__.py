"""Public domain schemas.

Everything exported here may be read by any component, including blind diagnosis.
Fault configuration and true simulator state are not here; they live in
:mod:`autotrace_ai.ground_truth`, which this package never imports.
"""

from autotrace_ai.schemas.base import EGO_ACTOR_ID, SCHEMA_VERSION, StrictModel, unit_of
from autotrace_ai.schemas.failure import (
    FailureMode,
    FailureSignature,
    SignatureEvent,
    SignatureEventKind,
)
from autotrace_ai.schemas.intervention import Component, Intervention
from autotrace_ai.schemas.io import from_json, load_json, load_scenario, save_json, to_json
from autotrace_ai.schemas.safety import (
    RequirementSet,
    SafetyEvaluationConfig,
    SafetyMetric,
    SafetyRequirement,
    Unit,
    Verdict,
)
from autotrace_ai.schemas.scenario import (
    AnyScenarioEvent,
    ControllerConfig,
    ControllerParameters,
    LaneChangeEvent,
    ScenarioConfig,
    ScenarioEvent,
    ScenarioType,
    SimulationConfig,
    SpeedChangeEvent,
    TrafficActorConfig,
    VehicleConfig,
)
from autotrace_ai.schemas.telemetry import (
    ControllerAction,
    ControllerState,
    ControllerStatus,
    EgoState,
    ExperimentMetadata,
    SimulationResult,
    TelemetrySample,
    TerminationReason,
    VehicleObservation,
)

__all__ = [
    "EGO_ACTOR_ID",
    "SCHEMA_VERSION",
    "AnyScenarioEvent",
    "Component",
    "ControllerAction",
    "ControllerConfig",
    "ControllerParameters",
    "ControllerState",
    "ControllerStatus",
    "EgoState",
    "ExperimentMetadata",
    "FailureMode",
    "FailureSignature",
    "Intervention",
    "LaneChangeEvent",
    "RequirementSet",
    "SafetyEvaluationConfig",
    "SafetyMetric",
    "SafetyRequirement",
    "ScenarioConfig",
    "ScenarioEvent",
    "ScenarioType",
    "SignatureEvent",
    "SignatureEventKind",
    "SimulationConfig",
    "SimulationResult",
    "SpeedChangeEvent",
    "StrictModel",
    "TelemetrySample",
    "TerminationReason",
    "TrafficActorConfig",
    "Unit",
    "VehicleConfig",
    "VehicleObservation",
    "Verdict",
    "from_json",
    "load_json",
    "load_scenario",
    "save_json",
    "to_json",
    "unit_of",
]
