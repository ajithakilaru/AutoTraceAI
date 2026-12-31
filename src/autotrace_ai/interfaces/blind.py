"""Interfaces that see public data only."""

from typing import Protocol, runtime_checkable

from autotrace_ai.schemas.intervention import Intervention
from autotrace_ai.schemas.investigation import ObservedRun
from autotrace_ai.schemas.scenario import ControllerConfig, ScenarioConfig
from autotrace_ai.schemas.system import SystemVersion
from autotrace_ai.schemas.telemetry import ControllerAction, ControllerStatus, VehicleObservation


@runtime_checkable
class DrivingController(Protocol):
    """A simulation-only controller for the vehicle under test.

    A controller receives the processed, possibly faulty observation and nothing else.
    It has no access to true simulator state or to the scenario's scripted events.
    """

    def reset(self, config: ControllerConfig, control_period_s: float) -> None:
        """Prepare for a new run and clear all internal state.

        Args:
            config: Set speed and tuning, in SI units.
            control_period_s: Time between two calls of :meth:`act`.
        """
        ...

    def act(self, observation: VehicleObservation) -> ControllerAction:
        """Return the command for the current control step.

        Must be deterministic: the same sequence of inputs after :meth:`reset` gives
        the same sequence of commands.
        """
        ...

    def status(self) -> ControllerStatus | None:
        """Return the internal state behind the last command, or ``None`` if there is none.

        Recorded in the telemetry next to the command. ``None`` before the first
        :meth:`act` and for controllers without internal state.
        """
        ...


@runtime_checkable
class CounterfactualSimulator(Protocol):
    """Runs counterfactuals of one original run on request of a blind investigation.

    The implementation belongs to the execution layer and holds the hidden configuration
    of the original run. The caller names what to change and gets back the public record
    of the run, the oracle's verdict and the failure signature, and nothing else.
    """

    def run(
        self, scenario: ScenarioConfig, intervention: Intervention, *, run_id: str
    ) -> ObservedRun:
        """Simulate ``scenario`` with the components of ``intervention`` nominal.

        A simulation that fails gives an ``invalid`` run, never a substitute result.
        """
        ...


@runtime_checkable
class StoredRunSimulators(Protocol):
    """Gives a counterfactual simulator for a stored run.

    The implementation looks up the hidden configuration of the run and keeps it.
    """

    def simulator_for(self, run_id: str) -> CounterfactualSimulator:
        """Return the simulator of a stored run.

        Raises:
            KeyError: If the run is not recorded.
        """
        ...


@runtime_checkable
class SystemRunner(Protocol):
    """Runs a named version of the driving software for a regression test."""

    @property
    def simulator_name(self) -> str:
        """Name of the simulator."""
        ...

    @property
    def simulator_version(self) -> str:
        """Version of the simulator."""
        ...

    def run(self, system: SystemVersion, scenario: ScenarioConfig, *, run_id: str) -> ObservedRun:
        """Simulate ``scenario`` with ``system`` and judge all its requirements.

        A simulation that fails gives an ``invalid`` run, never a substitute result.
        """
        ...
