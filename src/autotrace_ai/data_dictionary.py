"""Generate ``docs/data_dictionary.md`` from the schema models.

The field tables are produced from the models themselves, so the document cannot
drift from the code. Regenerate it after any schema change::

    uv run python -m autotrace_ai.data_dictionary
"""

import json
import sys
import types
from datetime import datetime
from enum import Enum
from pathlib import Path
from typing import Annotated, Any, Final, Literal, Union, get_args, get_origin

from pydantic import BaseModel
from pydantic.fields import FieldInfo
from pydantic_core import to_jsonable_python

from autotrace_ai.ground_truth import (
    ActorState,
    DatasetConfig,
    DatasetGroundTruth,
    ExperimentGroundTruth,
    ExperimentSpec,
    FaultConfig,
    FaultSampling,
    FaultType,
    GroundTruthTrace,
    MetricStatus,
    MetricValue,
    PlanStatus,
    RequirementStatus,
    RunRole,
    SafetyEvaluation,
    SafetyMetricResult,
    SafetyMetrics,
    SignalSample,
    SignalTrace,
    TelemetryRow,
    TelemetryTable,
    WorldState,
)
from autotrace_ai.ground_truth.investigation import HiddenSetup, InvestigationGroundTruth
from autotrace_ai.ground_truth.minimization import MinimizationGroundTruth
from autotrace_ai.ml.features import Availability, FeatureConfig, FeatureSet
from autotrace_ai.ml.pipeline import FeatureTableManifest
from autotrace_ai.schemas import (
    AttemptOutcome,
    BaseScenario,
    ClusteringAssignment,
    ClusteringConfig,
    ClusteringFeatureSet,
    ClusteringMethod,
    ClusteringModelMetadata,
    ClusteringResult,
    ClusterProfile,
    Component,
    Conclusion,
    ControllerAction,
    ControllerConfig,
    ControllerParameters,
    ControllerState,
    ControllerStatus,
    CounterfactualExperiment,
    DatasetManifest,
    Diagnosis,
    DiagnosisModel,
    DiagnosisSet,
    EgoState,
    EnvironmentChange,
    EnvironmentChangeKind,
    Evidence,
    EvidenceEffect,
    ExecutionStatus,
    ExperimentMetadata,
    ExperimentPurpose,
    FailureCriterion,
    FailureMode,
    FailureSignature,
    Finding,
    FindingStatus,
    GapMethod,
    Hypothesis,
    HypothesisKind,
    Intervention,
    Investigation,
    InvestigationConfig,
    InvestigationResult,
    InvestigationStrategy,
    InvestigationTermination,
    LaneChangeEvent,
    MinimizationAttempt,
    MinimizationConfig,
    MinimizationPhase,
    MinimizationResult,
    MinimizationStatus,
    ObservedRun,
    PartitionContents,
    PartitionName,
    Pipeline,
    RankedHypothesis,
    RegressionCase,
    RegressionCaseKind,
    RegressionComparison,
    RegressionOrigin,
    RegressionOutcome,
    RegressionReport,
    RequirementSet,
    RunLink,
    RunSummary,
    SafetyEvaluationConfig,
    SafetyMetric,
    SafetyRequirement,
    SamplingMethod,
    ScenarioComplexity,
    ScenarioConfig,
    ScenarioEvent,
    ScenarioType,
    SignatureEvent,
    SignatureEventKind,
    SimulationConfig,
    SimulationResult,
    SpeedChangeEvent,
    SystemVersion,
    TelemetryIndicator,
    TelemetrySample,
    TerminationReason,
    TrafficActorConfig,
    TriggerEvent,
    Unit,
    VehicleConfig,
    VehicleObservation,
    Verdict,
    unit_of,
)
from autotrace_ai.schemas.agent import (
    AgentConfig,
    AgentFinding,
    AgentRecord,
    ApprovalRecord,
    ApprovalRequest,
    ClaimKind,
    EvidenceItem,
    EvidenceRef,
    ExperimentDecision,
    Goal,
    HypothesisState,
    InvestigationStatus,
    ModelUsage,
    PolicyKind,
    RefusalReason,
    RejectedFinding,
    RequestInterpretation,
    ToolCall,
    ToolName,
    ToolResult,
    ToolStatus,
)

DEFAULT_OUTPUT: Final = Path("docs/data_dictionary.md")

PUBLIC_MODELS: Final[tuple[type[BaseModel], ...]] = (
    AgentRecord,
    AgentConfig,
    ModelUsage,
    RequestInterpretation,
    ToolCall,
    ToolResult,
    EvidenceItem,
    EvidenceRef,
    HypothesisState,
    ExperimentDecision,
    ApprovalRequest,
    ApprovalRecord,
    AgentFinding,
    RejectedFinding,
    ScenarioConfig,
    VehicleConfig,
    TrafficActorConfig,
    ScenarioEvent,
    SpeedChangeEvent,
    LaneChangeEvent,
    SimulationConfig,
    ControllerConfig,
    ControllerParameters,
    SafetyRequirement,
    RequirementSet,
    SafetyEvaluationConfig,
    VehicleObservation,
    ControllerAction,
    ControllerStatus,
    EgoState,
    TelemetrySample,
    ExperimentMetadata,
    SimulationResult,
    FailureSignature,
    SignatureEvent,
    Intervention,
    BaseScenario,
    DatasetManifest,
    PartitionContents,
    Investigation,
    CounterfactualExperiment,
    EnvironmentChange,
    InvestigationConfig,
    TelemetryIndicator,
    Hypothesis,
    ObservedRun,
    RunSummary,
    Evidence,
    Finding,
    RunLink,
    InvestigationResult,
    MinimizationConfig,
    TriggerEvent,
    FailureCriterion,
    ScenarioComplexity,
    MinimizationAttempt,
    MinimizationResult,
    SystemVersion,
    RegressionCase,
    RegressionOrigin,
    RegressionComparison,
    RegressionReport,
    FeatureConfig,
    FeatureTableManifest,
    ClusteringConfig,
    ClusteringAssignment,
    ClusteringModelMetadata,
    ClusteringResult,
    ClusterProfile,
    RankedHypothesis,
    Diagnosis,
    DiagnosisSet,
    DiagnosisModel,
)

PRIVATE_MODELS: Final[tuple[type[BaseModel], ...]] = (
    FaultConfig,
    ExperimentSpec,
    ExperimentGroundTruth,
    ActorState,
    WorldState,
    GroundTruthTrace,
    SignalSample,
    SignalTrace,
    TelemetryRow,
    TelemetryTable,
    MetricValue,
    SafetyMetrics,
    SafetyMetricResult,
    SafetyEvaluation,
    DatasetConfig,
    FaultSampling,
    DatasetGroundTruth,
    HiddenSetup,
    InvestigationGroundTruth,
    MinimizationGroundTruth,
)

ENUMS: Final[tuple[type[Enum], ...]] = (
    ToolName,
    ToolStatus,
    Goal,
    RefusalReason,
    ClaimKind,
    PolicyKind,
    InvestigationStatus,
    ScenarioType,
    SafetyMetric,
    Unit,
    TerminationReason,
    ControllerState,
    FailureMode,
    SignatureEventKind,
    Verdict,
    MetricStatus,
    RequirementStatus,
    FaultType,
    Component,
    SamplingMethod,
    PartitionName,
    ClusteringFeatureSet,
    ClusteringMethod,
    ExecutionStatus,
    FindingStatus,
    HypothesisKind,
    ExperimentPurpose,
    EnvironmentChangeKind,
    EvidenceEffect,
    Conclusion,
    InvestigationStrategy,
    InvestigationTermination,
    MinimizationPhase,
    AttemptOutcome,
    MinimizationStatus,
    Pipeline,
    GapMethod,
    RegressionCaseKind,
    RegressionOutcome,
    RunRole,
    PlanStatus,
    FeatureSet,
    Availability,
)

_SCALAR_NAMES: Final[dict[type, str]] = {
    float: "float",
    int: "int",
    str: "string",
    bool: "bool",
    datetime: "datetime",
}

_HEADER: Final = """\
# Data dictionary

This file is generated from the schema models by
`uv run python -m autotrace_ai.data_dictionary`. Do not edit it by hand; change the
models and regenerate. A test fails if the file is out of date.

## Conventions

### Units

All quantities are in SI units. The unit is part of the field name:

| Suffix | Unit | Quantity |
|---|---|---|
| `_s` | s | time, duration |
| `_m` | m | position, distance, length |
| `_mps` | m/s | speed |
| `_mps2` | m/s² | acceleration |
| `_mps3` | m/s³ | jerk (rate of change of acceleration) |
| `_rad` | rad | angle |
| `_per_s` | 1/s | controller gain |
| `_per_s2` | 1/s² | controller gain |

Enumerations spell units in ASCII: `Unit` has the values `m`, `s`, `m/s^2` and `m/s^3`.

Because unknown fields are rejected, a file that uses another unit, for example
`initial_speed_kph`, fails validation instead of being misread. The value ranges in
the tables below also catch most unit mistakes: a speed of 108, meant as km/h, is
above the limit of 70 m/s. Two fields have no suffix because their unit depends on
the metric: `threshold` and `value`, whose unit is given by the neighbouring `unit` field.

### Frames and signs

- Positions are measured along the road, from its start to the centre of the vehicle.
- Lane 0 is the rightmost lane. Lane indices increase to the left.
- Distances between vehicles are bumper-to-bumper gaps.
- Relative speed is lead speed minus ego speed, so it is negative while the gap closes.
- Commanded and measured accelerations are signed: negative means braking.
- Limits named `max_deceleration_mps2` and the `acceleration_mps2` of a speed-change
  event are positive magnitudes.
- Steering angle and lateral position are positive to the left.

### General rules

- Models are immutable. Unknown fields, NaN and infinity are rejected.
- Times are simulation times, starting at 0 at the beginning of a run.
- `schema_version` is 1 for every model described here.
- Identifiers: actor identifiers match `^[a-z][a-z0-9_]{0,31}$` and `ego` is reserved;
  requirement identifiers match `^SR-[0-9]{3}$`; hashes are 64 lowercase hex characters.

### Visibility

| Tier | Package | Who may read it |
|---|---|---|
| Public | `autotrace_ai.schemas` | Every component, including blind diagnosis. |
| True state and signals | `autotrace_ai.ground_truth.reference` | Execution loop, safety oracle. |
| Telemetry table | `autotrace_ai.ground_truth.telemetry` | Execution layer, safety oracle. |
| Safety evaluation | `autotrace_ai.ground_truth.evaluation` | Execution layer, evaluator. |
| Fault labels | `autotrace_ai.ground_truth.faults` | Fault injection, offline scoring. |

`Intervention` is public: it names components, never a fault, so a blind
counterfactual may request one. `SignalSample` pairs the true and the perceived
observation, and the commanded and the applied command, so it is ground truth. The
`TelemetryTable` puts true and observed signals side by side, and the metric values of
a `SafetyEvaluation` are true distances and times, so both are ground truth. A blind
component learns about a failure only through the public `FailureSignature`, and
`Verdict` and `SafetyEvaluationConfig` are public too.

### Hashing

`ScenarioConfig.scenario_hash()` is the SHA-256 of the canonical JSON of the scenario
(sorted keys, compact separators), without `name` and `description`. Actors, events
and requirements are stored in sorted order, so the order in a file does not matter.
`ExperimentSpec.experiment_hash()` combines the scenario hash with the fault
configuration and is private.

### Serialisation

`autotrace_ai.schemas.io` reads and writes every model as UTF-8 JSON
(`load_json`, `save_json`, `from_json`, `to_json`, `load_scenario`). Example files
are in `configs/scenarios/`, `configs/controllers/`, `configs/faults/` and
`configs/safety/`. Scenarios
can also be built in code with `autotrace_ai.scenarios`.

### Cross-field validation

Beyond the per-field ranges in the tables, these rules are checked:

- **VehicleConfig**: the initial speed does not exceed the maximum speed.
- **SimulationConfig**: the control period is a whole multiple of the time step, and
  the duration is a whole multiple of the control period.
- **SafetyRequirement**: `no_collision` has no threshold; every other metric needs a
  threshold in its unit: `min_distance` in m (at most 100), `min_time_to_collision` in
  s (at most 10), `min_time_headway` in s (at most 5), `max_brake_response_time` in s
  (at most 10), `max_deceleration` in m/s^2 (at most 15), `max_jerk` in m/s^3 (at most
  500), `max_time_below_critical_ttc` in s (at most 300). `min_*` metrics are lower
  limits, `max_*` metrics upper limits.
- **RequirementSet**: requirement identifiers are unique; stored sorted.
- **ScenarioConfig**:
  - actor and requirement identifiers are unique;
  - every vehicle starts in an existing lane and is narrower than the lane;
  - vehicles in the same lane do not overlap at the start;
  - the controller set speed, acceleration limit and AEB deceleration do not exceed
    the ego vehicle's limits;
  - every event refers to an existing actor and starts before the scenario ends;
  - an actor has no two events of the same kind at the same time;
  - a speed change alters the speed, stays within the actor's maximum speed and does
    not demand more acceleration or deceleration than the actor's limits;
  - a lane change goes to an adjacent, existing lane, ends before the scenario ends
    and does not overlap another lane change of the same actor;
  - `emergency_braking` has a vehicle ahead in the ego lane braking at 4 m/s² or more;
  - `cut_in` has an actor changing into the ego lane;
  - `stop_and_go` has a vehicle ahead in the ego lane that slows down and speeds up;
  - background actors do not count for the three scenario-type rules above, so removing
    them (`without_background()`) always leaves a valid scenario.
- **ControllerParameters**: the AEB deceleration is at least the ACC deceleration
  limit, and the standstill hold deceleration is at most the ACC limit.
- **VehicleObservation**: lead distance and relative speed are present exactly when a
  lead is detected.
- **SimulationResult** and **GroundTruthTrace**: step indices are consecutive from 0
  and times increase strictly. A collision time is present exactly when the run ended
  in a collision.
- **FaultConfig**: each fault type takes exactly its own parameter; the bias is not
  zero; nominal operation has no parameters.
- **ExperimentSpec**: the fault activates before the scenario ends.
- **Intervention**: each component at most once; stored sorted.
- **SignalTrace**: step indices are consecutive from 0 and times increase strictly.
- **WorldState**: the ego state is named `ego` and actor identifiers are unique.
- **SafetyMetricResult**: a violation time is present exactly when the status is
  `violated`; a value or threshold needs its unit.
- **FailureSignature**: the event pattern is in time order, and its requirement
  violations name exactly the violated requirements.
- **SignatureEvent**: `requirement_id` is set exactly for requirement violations.
- **TelemetryRow**: the target values are all present exactly when there is a target;
  observed lead values exactly when a lead is detected; ideal values together;
  controller state and AEB flag together; a collision partner only with a collision.
- **TelemetryTable**: step indices are consecutive from 0 and times increase strictly.
- **MetricValue**: a value is present exactly for the statuses `valid` and
  `lower_bound`.
- **SafetyMetrics**: a collision time is present exactly when there is a collision.
- **MinimizationAttempt**: reasons are present exactly if the attempt was not accepted, and
  a run exactly if the candidate was valid.
- **MinimizationResult**: the accepted attempts lead from the original to the minimized
  scenario, and the complexities and the status follow from the scenarios and attempts.
- **SystemVersion**: the basic pipeline has no options.
- **RegressionCase**: scenario hash, seed, signature and relevant requirements match the
  scenario; a failure signature is present exactly for a failure case.
- **RegressionComparison**: the outcome follows from the two runs, which are of one scenario.
- **SafetyEvaluation**: the verdict is `fail` exactly when a requirement is violated;
  `pass` needs metrics, at least one requirement and every requirement satisfied;
  `invalid` needs a reason; the first violation time is the earliest of the results.
"""


def _type_name(annotation: Any) -> str:
    """Return a short, readable name for a field annotation."""
    if annotation is None or annotation is type(None):
        return "null"
    origin = get_origin(annotation)
    args = get_args(annotation)
    if origin is Annotated:
        return _type_name(args[0])
    if origin in (Union, types.UnionType):
        return " or ".join(_type_name(arg) for arg in args)
    if origin is tuple:
        return f"list of {_type_name(args[0])}"
    if origin is dict:
        return f"map of {_type_name(args[0])} to {_type_name(args[1])}"
    if origin is Literal:
        return " or ".join(f'"{arg}"' if isinstance(arg, str) else str(arg) for arg in args)
    if isinstance(annotation, type):
        return _SCALAR_NAMES.get(annotation, annotation.__name__)
    return str(annotation)


def _constraints(field: FieldInfo) -> str:
    """Return the value constraints of a field as readable text."""
    parts: list[str] = []
    for item in field.metadata:
        for attribute, symbol in (("gt", ">"), ("ge", "≥"), ("lt", "<"), ("le", "≤")):
            bound = getattr(item, attribute, None)
            if bound is not None:
                parts.append(f"{symbol} {bound if isinstance(bound, int) else format(bound, 'g')}")
        min_length = getattr(item, "min_length", None)
        if min_length is not None:
            parts.append(f"length ≥ {min_length}")
        max_length = getattr(item, "max_length", None)
        if max_length is not None:
            parts.append(f"length ≤ {max_length}")
        pattern = getattr(item, "pattern", None)
        if pattern is not None:
            parts.append(f"matches `{pattern}`")
    return ", ".join(parts) if parts else "-"


def _default(field: FieldInfo) -> str:
    """Return the default of a field, or ``required``."""
    if field.is_required():
        return "required"
    return f"`{json.dumps(to_jsonable_python(field.get_default(call_default_factory=True)))}`"


def _first_paragraph(text: str | None) -> str:
    """Return the first paragraph of a docstring as one line."""
    paragraph = (text or "").strip().split("\n\n")[0]
    return " ".join(line.strip() for line in paragraph.splitlines())


def _model_section(model: type[BaseModel]) -> str:
    lines = [
        f"### {model.__name__}",
        "",
        _first_paragraph(model.__doc__),
        "",
        "| Field | Type | Unit | Constraints | Default | Description |",
        "|---|---|---|---|---|---|",
    ]
    for name, field in model.model_fields.items():
        lines.append(
            f"| `{name}` | {_type_name(field.annotation)} | {unit_of(name) or '-'} "
            f"| {_constraints(field)} | {_default(field)} | {field.description or ''} |"
        )
    return "\n".join(lines) + "\n"


def _enum_section(enum: type[Enum]) -> str:
    values = ", ".join(f"`{member.value}`" for member in enum)
    return f"### {enum.__name__}\n\n{_first_paragraph(enum.__doc__)}\n\nValues: {values}\n"


_SIGNALS_INTRO: Final = """\
## Telemetry signals

`TelemetryTable` holds one `TelemetryRow` per control step, so signals are sampled at
the control rate `1 / control_period_s`: 10 Hz in every sample scenario. A collision
ends a run at the physics step where it is detected, so the last interval of a
collision run can be shorter, by whole physics steps (0.05 s in the samples). The table
is built by `autotrace_ai.telemetry.recording.build_telemetry`.

*Tier* says whether the same value is also on the public channel (`SimulationResult`)
or only in ground truth. *Availability* says when the value is present; otherwise it is
null. The *target* is the nearest vehicle ahead in the ego's path, from true geometry;
the *lead* is what the controller's lane-based sensor reports. Definitions of the
geometry and of every safety metric are in `docs/safety_metrics.md`.

| Signal | Unit | Tier | Availability | Definition |
|---|---|---|---|---|
"""


def _signal_section() -> str:
    lines = []
    for name, field in TelemetryRow.model_fields.items():
        extra = field.json_schema_extra
        if not isinstance(extra, dict):
            raise TypeError(f"TelemetryRow.{name} has no tier and availability")
        lines.append(
            f"| `{name}` | {unit_of(name) or '-'} | {extra['tier']} | {extra['availability']} "
            f"| {field.description or ''} |"
        )
    return _SIGNALS_INTRO + "\n".join(lines) + "\n"


def render() -> str:
    """Return the complete data dictionary as Markdown text."""
    sections = [
        _HEADER,
        _signal_section(),
        "## Public schemas\n\nReadable by every component.\n",
        *(_model_section(model) for model in PUBLIC_MODELS),
        "## Private ground-truth schemas\n\n"
        "Never readable by blind diagnosis. See the visibility table above.\n",
        *(_model_section(model) for model in PRIVATE_MODELS),
        "## Enumerations\n",
        *(_enum_section(enum) for enum in ENUMS),
    ]
    return "\n".join(sections)


def main(argv: list[str] | None = None) -> None:
    """Write the data dictionary to the path given as first argument, or the default."""
    args = sys.argv[1:] if argv is None else argv
    output = Path(args[0]) if args else DEFAULT_OUTPUT
    output.write_text(render(), encoding="utf-8", newline="\n")


if __name__ == "__main__":
    main()
