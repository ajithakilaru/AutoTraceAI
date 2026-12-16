"""An ideal lead-vehicle sensor, computed from true simulator state."""

from typing import Final

from autotrace_ai.ground_truth.reference import WorldState
from autotrace_ai.schemas.base import EGO_ACTOR_ID
from autotrace_ai.schemas.scenario import ScenarioConfig
from autotrace_ai.schemas.telemetry import VehicleObservation

DEFAULT_DETECTION_RANGE_M: Final = 150.0


class IdealLeadObservationProcessor:
    """Reports the nearest vehicle ahead in the ego lane, without noise or delay.

    This is a deliberately simple stand-in for perception:

    * "In the ego lane" means the vehicle centre is in the same lane as the ego centre,
      so a cutting-in vehicle becomes the lead when its centre crosses the lane line.
    * The gap is bumper to bumper along the road, using the configured lengths.
    * There is no field of view, no occlusion and no false or missed detection, other
      than vehicles beyond ``detection_range_m``.

    Faults are added downstream by a ``FaultInjector``, never here.

    Args:
        detection_range_m: Largest gap at which a lead vehicle is reported.
    """

    def __init__(self, detection_range_m: float = DEFAULT_DETECTION_RANGE_M) -> None:
        if not 0.0 < detection_range_m <= 500.0:
            raise ValueError("detection_range_m must be in (0, 500] m")
        self._detection_range_m = detection_range_m
        self._lengths_m: dict[str, float] | None = None

    def reset(self, scenario: ScenarioConfig) -> None:
        """Take the vehicle lengths of ``scenario``."""
        self._lengths_m = {EGO_ACTOR_ID: scenario.ego.length_m} | {
            actor.actor_id: actor.vehicle.length_m for actor in scenario.actors
        }

    def observe(self, world: WorldState) -> VehicleObservation:
        """Return the fault-free observation for ``world``."""
        if self._lengths_m is None:
            raise RuntimeError("call reset(scenario) before observe()")
        ego = world.ego
        ahead = [
            actor
            for actor in world.actors
            if actor.lane_index == ego.lane_index and actor.position_m > ego.position_m
        ]
        if not ahead:
            return VehicleObservation(ego_speed_mps=ego.speed_mps, lead_detected=False)
        lead = min(ahead, key=lambda actor: actor.position_m)
        gap_m = (
            lead.position_m
            - self._lengths_m[lead.actor_id] / 2
            - (ego.position_m + self._lengths_m[EGO_ACTOR_ID] / 2)
        )
        if gap_m > self._detection_range_m:
            return VehicleObservation(ego_speed_mps=ego.speed_mps, lead_detected=False)
        return VehicleObservation(
            ego_speed_mps=ego.speed_mps,
            lead_detected=True,
            lead_distance_m=max(0.0, gap_m),  # overlapping vehicles report a zero gap
            lead_relative_speed_mps=lead.speed_mps - ego.speed_mps,
        )
