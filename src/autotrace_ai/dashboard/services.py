"""What the dashboard may ask the execution layer to do.

The pages see only this protocol and public records. :class:`LabRun` also carries the true
trajectories and metrics, because a laboratory run is set up by the user and hides nothing.
"""

from collections.abc import Callable, Collection
from dataclasses import dataclass
from pathlib import Path
from typing import Protocol

from autotrace_ai.schemas.agent import AgentRecord, ApprovalRequest, PolicyKind
from autotrace_ai.schemas.investigation import InvestigationConfig, InvestigationResult, ObservedRun
from autotrace_ai.schemas.minimization import MinimizationConfig, MinimizationResult
from autotrace_ai.schemas.regression import RegressionReport
from autotrace_ai.schemas.scenario import ScenarioConfig
from autotrace_ai.schemas.system import SystemVersion

Progress = Callable[[str, int, int], None]
"""Told what is happening, how much is done and how much there is at most."""

Approver = Callable[[ApprovalRequest], bool]


class WorkbenchError(Exception):
    """A request cannot be carried out. The message is written for the user."""


@dataclass(frozen=True)
class VehicleTrack:
    """True motion of one vehicle, one entry per control step."""

    length_m: float
    width_m: float
    x_m: tuple[float, ...]
    y_m: tuple[float, ...]
    heading_rad: tuple[float, ...]
    speed_mps: tuple[float, ...]


@dataclass(frozen=True)
class Replay:
    """The recorded motion of every vehicle. ``y_m`` is measured from the centre of lane 0."""

    times_s: tuple[float, ...]
    tracks: dict[str, VehicleTrack]
    lane_count: int
    lane_width_m: float
    collision_time_s: float | None


@dataclass(frozen=True)
class RequirementRow:
    """Outcome of one requirement, as decided by the safety oracle."""

    requirement_id: str
    metric: str
    limit: str
    worst_value: str
    status: str
    first_violation: str


@dataclass(frozen=True)
class LabRun:
    """A run of a user's scenario, without any injected fault."""

    run_id: str
    scenario: ScenarioConfig
    system: SystemVersion
    observed: ObservedRun
    metrics: tuple[tuple[str, str], ...]
    requirements: tuple[RequirementRow, ...]
    invalid_reasons: tuple[str, ...]
    replay: Replay
    reused: bool


class Workbench(Protocol):
    """Runs experiments with the existing engines and stores the results.

    Every method raises :class:`WorkbenchError` if the request is not possible. A finished
    experiment with the same inputs is returned instead of being simulated again.
    """

    def simulate(
        self, scenario: ScenarioConfig, system: SystemVersion, progress: Progress
    ) -> LabRun:
        """Run a scenario with a version of the driving software and judge it."""
        ...

    def lab_run(self, run_id: str) -> LabRun:
        """Load a stored laboratory run."""
        ...

    def investigate(
        self,
        store: Path,
        run_id: str,
        config: InvestigationConfig,
        hypothesis_ids: Collection[str] | None,
        progress: Progress,
    ) -> InvestigationResult:
        """Test hypotheses about a failed run: the named ones, or all in ranked order."""
        ...

    def minimize(
        self, store: Path, run_id: str, config: MinimizationConfig, progress: Progress
    ) -> MinimizationResult:
        """Shrink the scenario of a failed run while its failure is preserved."""
        ...

    def run_regression(
        self, candidate: SystemVersion, baseline: SystemVersion | None, progress: Progress
    ) -> RegressionReport:
        """Compare two versions on every regression case."""
        ...

    def ask(
        self,
        store: Path,
        request: str,
        policy: PolicyKind,
        max_simulations: int,
        progress: Progress,
        approve: Approver,
    ) -> AgentRecord:
        """Let the investigation agent answer a request."""
        ...

    def language_model_problem(self) -> str | None:
        """Return why no language model can be used, or ``None`` if one is configured."""
        ...
