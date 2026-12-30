"""Several synthetic faults in one run, to study failures with interacting causes."""

from collections.abc import Sequence

from autotrace_ai.faults.injector import SyntheticFaultInjector
from autotrace_ai.ground_truth.faults import FaultConfig
from autotrace_ai.schemas.intervention import Intervention
from autotrace_ai.schemas.scenario import ScenarioConfig
from autotrace_ai.schemas.telemetry import ControllerAction, VehicleObservation


class CompositeFaultInjector:
    """Applies one fault per component at the same time.

    Implements :class:`autotrace_ai.interfaces.execution.FaultInjector`. The mechanisms act
    on different signals (observed distance, observed relative speed, applied braking), so
    the order in which they are applied does not matter. With a single fault it behaves
    exactly like :class:`~autotrace_ai.faults.injector.SyntheticFaultInjector`.
    """

    def __init__(self, additional_faults: Sequence[FaultConfig] = ()) -> None:
        """Create the injector.

        Args:
            additional_faults: Faults applied besides the one given to :meth:`reset`.
        """
        self._additional = tuple(additional_faults)
        self._injectors: list[SyntheticFaultInjector] = []

    def reset(
        self,
        fault: FaultConfig,
        scenario: ScenarioConfig,
        intervention: Intervention | None = None,
    ) -> None:
        """Prepare for a new run with ``fault`` and the additional faults.

        Raises:
            ValueError: If two faults have the same type.
        """
        faults = (fault, *self._additional)
        if len({f.fault_type for f in faults}) != len(faults):
            raise ValueError("each fault type may be injected at most once")
        self._injectors = [SyntheticFaultInjector() for _ in faults]
        for injector, one in zip(self._injectors, faults, strict=True):
            injector.reset(one, scenario, intervention)

    def apply_to_observation(
        self, observation: VehicleObservation, time_s: float
    ) -> VehicleObservation:
        """Return the observation the controller receives at ``time_s``."""
        for injector in self._require_ready():
            observation = injector.apply_to_observation(observation, time_s)
        return observation

    def apply_to_action(self, action: ControllerAction, time_s: float) -> ControllerAction:
        """Return the command that reaches the vehicle at ``time_s``."""
        for injector in self._require_ready():
            action = injector.apply_to_action(action, time_s)
        return action

    def _require_ready(self) -> list[SyntheticFaultInjector]:
        if not self._injectors:
            raise RuntimeError("call reset(fault, scenario) before applying the injector")
        return self._injectors
