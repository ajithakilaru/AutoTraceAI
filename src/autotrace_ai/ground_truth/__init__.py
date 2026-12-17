"""Private experiment ground truth.

Two kinds of hidden data live here:

* fault labels (:mod:`autotrace_ai.ground_truth.faults`), read only by the simulation
  execution layer (fault injection) and by the offline scoring of a finished diagnosis;
* true kinematics and true signals (:mod:`autotrace_ai.ground_truth.reference`), read
  only by the execution loop, the safety oracle and evaluation.

Blind components (``schemas``, ``scenarios``, ``interfaces.blind``, ``control``,
``diagnosis``, ``counterfactual``, ``minimization``, ``regression``, ``agents``,
``dashboard``) must not import this package. ``tests/test_boundary.py`` enforces that,
and lists which modules may read fault labels at all.
"""

from autotrace_ai.ground_truth.faults import (
    ExperimentGroundTruth,
    ExperimentSpec,
    FaultConfig,
    FaultType,
)
from autotrace_ai.ground_truth.reference import (
    ActorState,
    GroundTruthTrace,
    SafetyMetricResult,
    SignalSample,
    SignalTrace,
    WorldState,
)

__all__ = [
    "ActorState",
    "ExperimentGroundTruth",
    "ExperimentSpec",
    "FaultConfig",
    "FaultType",
    "GroundTruthTrace",
    "SafetyMetricResult",
    "SignalSample",
    "SignalTrace",
    "WorldState",
]
