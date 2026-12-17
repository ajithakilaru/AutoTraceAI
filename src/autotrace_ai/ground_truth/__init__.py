"""Private experiment ground truth.

Three kinds of hidden data live here:

* fault labels (:mod:`autotrace_ai.ground_truth.faults`), read only by the simulation
  execution layer (fault injection) and by the offline scoring of a finished diagnosis;
* true kinematics and true signals (:mod:`autotrace_ai.ground_truth.reference`) and the
  telemetry table that puts them next to the observed signals
  (:mod:`autotrace_ai.ground_truth.telemetry`), read only by the execution loop, the
  safety oracle and evaluation;
* the safety oracle's metrics and verdicts (:mod:`autotrace_ai.ground_truth.evaluation`),
  which are computed from true kinematics.

Blind components (``schemas``, ``scenarios``, ``interfaces.blind``, ``control``,
``diagnosis``, ``counterfactual``, ``minimization``, ``regression``, ``agents``,
``dashboard``) must not import this package. ``tests/test_boundary.py`` enforces that,
and lists which modules may read fault labels at all.
"""

from autotrace_ai.ground_truth.evaluation import (
    MetricStatus,
    MetricValue,
    RequirementStatus,
    SafetyEvaluation,
    SafetyMetricResult,
    SafetyMetrics,
)
from autotrace_ai.ground_truth.faults import (
    ExperimentGroundTruth,
    ExperimentSpec,
    FaultConfig,
    FaultType,
)
from autotrace_ai.ground_truth.reference import (
    ActorState,
    GroundTruthTrace,
    SignalSample,
    SignalTrace,
    WorldState,
)
from autotrace_ai.ground_truth.telemetry import TelemetryRow, TelemetryTable

__all__ = [
    "ActorState",
    "ExperimentGroundTruth",
    "ExperimentSpec",
    "FaultConfig",
    "FaultType",
    "GroundTruthTrace",
    "MetricStatus",
    "MetricValue",
    "RequirementStatus",
    "SafetyEvaluation",
    "SafetyMetricResult",
    "SafetyMetrics",
    "SignalSample",
    "SignalTrace",
    "TelemetryRow",
    "TelemetryTable",
    "WorldState",
]
