"""The synthetic fault injector: the ``FaultInjector`` used by the execution loop."""

from typing import Final

from autotrace_ai.faults.mechanisms import (
    BrakingResponseDelay,
    DistanceObservationBias,
    RelativeSpeedObservationDelay,
)
from autotrace_ai.ground_truth.faults import FaultConfig, FaultType
from autotrace_ai.schemas.intervention import Component, Intervention
from autotrace_ai.schemas.scenario import ScenarioConfig
from autotrace_ai.schemas.telemetry import ControllerAction, VehicleObservation

FAULT_COMPONENT: Final[dict[FaultType, Component | None]] = {
    FaultType.NOMINAL: None,
    FaultType.BRAKING_RESPONSE_DELAY: Component.BRAKE_ACTUATION,
    FaultType.DISTANCE_OBSERVATION_BIAS: Component.DISTANCE_SENSING,
    FaultType.RELATIVE_VELOCITY_OBSERVATION_DELAY: Component.RELATIVE_SPEED_SENSING,
}
"""The component each mechanism acts on. Private: it links a fault to a component."""

_ObservationMechanism = DistanceObservationBias | RelativeSpeedObservationDelay


class SyntheticFaultInjector:
    """Applies one synthetic fault, F00 to F03, to the controller's signals.

    Implements :class:`autotrace_ai.interfaces.execution.FaultInjector`. It belongs to
    the simulation execution layer: it holds the hidden fault configuration and is
    never handed to the controller or to any blind component.

    An :class:`~autotrace_ai.schemas.Intervention` that restores the faulty component
    disables the mechanism for the whole run, which makes the run identical to a
    nominal one. Restoring any other component changes nothing.

    Calls must follow the execution loop: :meth:`reset`, then for every control step
    :meth:`apply_to_observation` and :meth:`apply_to_action` with the same, strictly
    increasing time.
    """

    def __init__(self) -> None:
        self._observation_mechanism: _ObservationMechanism | None = None
        self._action_mechanism: BrakingResponseDelay | None = None
        self._ready = False

    def reset(
        self,
        fault: FaultConfig,
        scenario: ScenarioConfig,
        intervention: Intervention | None = None,
    ) -> None:
        """Prepare for a new run and clear every buffer.

        Args:
            fault: The hidden fault configuration; nominal changes nothing.
            scenario: The scenario of the run. The mechanisms do not depend on it.
            intervention: Components to keep nominal, if any.
        """
        del scenario  # part of the interface; the synthetic mechanisms do not need it
        restored = intervention or Intervention()
        self._observation_mechanism = None
        self._action_mechanism = None
        component = FAULT_COMPONENT[fault.fault_type]
        if component is not None and not restored.restores(component):
            start_s = fault.activation_time_s
            if fault.fault_type is FaultType.BRAKING_RESPONSE_DELAY:
                assert fault.delay_s is not None  # guaranteed by FaultConfig
                self._action_mechanism = BrakingResponseDelay(fault.delay_s, start_s)
            elif fault.fault_type is FaultType.DISTANCE_OBSERVATION_BIAS:
                assert fault.bias_m is not None
                self._observation_mechanism = DistanceObservationBias(fault.bias_m, start_s)
            else:
                assert fault.delay_s is not None
                self._observation_mechanism = RelativeSpeedObservationDelay(fault.delay_s, start_s)
        self._ready = True

    @property
    def active_component(self) -> Component | None:
        """The component a mechanism acts on in this run, or ``None`` if none does."""
        mechanism = self._action_mechanism or self._observation_mechanism
        return None if mechanism is None else mechanism.component

    def apply_to_observation(
        self, observation: VehicleObservation, time_s: float
    ) -> VehicleObservation:
        """Return the observation the controller receives at ``time_s``.

        Raises:
            RuntimeError: If :meth:`reset` has not been called.
        """
        self._require_ready()
        if self._observation_mechanism is None:
            return observation
        return self._observation_mechanism.apply(observation, time_s)

    def apply_to_action(self, action: ControllerAction, time_s: float) -> ControllerAction:
        """Return the command that reaches the vehicle at ``time_s``.

        Raises:
            RuntimeError: If :meth:`reset` has not been called.
        """
        self._require_ready()
        if self._action_mechanism is None:
            return action
        return self._action_mechanism.apply(action, time_s)

    def _require_ready(self) -> None:
        if not self._ready:
            raise RuntimeError("call reset(fault, scenario) before applying the injector")
