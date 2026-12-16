"""Private experiment ground truth.

Two kinds of hidden data live here:

* fault labels (:mod:`autotrace_ai.ground_truth.faults`), read only by fault
  injection and by the offline scoring of a finished diagnosis;
* true kinematics (:mod:`autotrace_ai.ground_truth.reference`), read only by the
  execution loop and the safety oracle.

Blind components (``schemas``, ``interfaces.blind``, ``diagnosis``, ``counterfactual``,
``minimization``, ``regression``, ``agents``, ``dashboard``) must not import this
package. ``tests/test_boundary.py`` enforces that.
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
    "WorldState",
]
