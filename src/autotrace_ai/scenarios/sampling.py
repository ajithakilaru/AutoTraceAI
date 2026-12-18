"""Parameterised scenario generation: Latin hypercube or constrained random sampling.

Each scenario type has a :class:`ParameterSpace`: named parameter ranges, a builder that
turns one point into a :class:`~autotrace_ai.schemas.ScenarioConfig`, and constraints a
point must meet. A point is *accepted* only if the constraints hold, the builder
produces a valid scenario and the scenario passes the feasibility check.

* **Latin hypercube** (the default): every parameter's range is cut into ``count``
  equal strata and each stratum is used exactly once, with a uniform position inside
  it. A rejected point is replaced by a constrained random draw, so the stratification
  is exact only when nothing is rejected; :class:`SamplingResult` reports how many were.
* **Random**: independent uniform draws, repeated until a point is accepted.

All randomness comes from the ``numpy.random.Generator`` passed in, which the caller
seeds. Values are rounded (0.1 by default) so that scenario files stay readable and
hashes stable. The ranges are project-specific choices, documented in
``docs/datasets.md``; they are not taken from any standard or naturalistic data.

This module is public: it knows nothing about faults.
"""

import math
from collections import Counter
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field
from typing import Final

import numpy as np
from pydantic import ValidationError

from autotrace_ai.hashing import sha256_hex
from autotrace_ai.scenarios import builders
from autotrace_ai.scenarios.feasibility import ScenarioFeasibilityError
from autotrace_ai.schemas.dataset import BaseScenario, SamplingMethod
from autotrace_ai.schemas.scenario import ControllerParameters, ScenarioConfig, ScenarioType

Parameters = Mapping[str, float]

MAX_ATTEMPTS_PER_POINT: Final = 200
"""Draws tried for one point before the space is declared too constrained."""

TYPE_CODES: Final[dict[ScenarioType, str]] = {
    ScenarioType.EMERGENCY_BRAKING: "eb",
    ScenarioType.CUT_IN: "ci",
    ScenarioType.STOP_AND_GO: "sg",
}
"""Two-letter code of each scenario type, used in base scenario identifiers."""


@dataclass(frozen=True)
class ParameterRange:
    """A sampled parameter: its name (with unit suffix), range and rounding.

    Attributes:
        name: Parameter name; it ends in a unit suffix such as ``_m`` or ``_mps``.
        low: Smallest value.
        high: Largest value.
        decimals: Decimal places the value is rounded to.
    """

    name: str
    low: float
    high: float
    decimals: int = 1

    def value_at(self, unit: float) -> float:
        """Return the value at position ``unit`` in [0, 1] of the range, rounded."""
        value = self.low + min(max(float(unit), 0.0), 1.0) * (self.high - self.low)
        return float(round(min(max(value, self.low), self.high), self.decimals))


Builder = Callable[[Parameters, ControllerParameters, int, str], ScenarioConfig]
Constraint = Callable[[Parameters], str | None]


@dataclass(frozen=True)
class ParameterSpace:
    """The sampled parameters of one scenario type and how to build a scenario from them.

    Attributes:
        scenario_type: The type of scenario built.
        ranges: The sampled parameters.
        build: Builds a scenario from a point, a controller tuning, a seed and a name.
        constraints: Each returns a problem description, or ``None`` if the point is fine.
            A rejection is counted under the constraint's name.
    """

    scenario_type: ScenarioType
    ranges: tuple[ParameterRange, ...]
    build: Builder
    constraints: tuple[Constraint, ...] = ()

    def point(self, units: Sequence[float]) -> dict[str, float]:
        """Return the parameter values at unit-cube coordinates ``units``."""
        return {r.name: r.value_at(u) for r, u in zip(self.ranges, units, strict=True)}

    def rejection(
        self, parameters: Parameters, controller: ControllerParameters
    ) -> tuple[str, str] | None:
        """Return why ``parameters`` are rejected, or ``None`` if they are accepted.

        Returns:
            ``(category, detail)``: the category is the name of the failed constraint,
            ``invalid`` (schema validation) or ``infeasible`` (feasibility check).
        """
        for constraint in self.constraints:
            problem = constraint(parameters)
            if problem is not None:
                return constraint.__name__.lstrip("_"), problem
        try:
            self.build(parameters, controller, 0, "candidate")
        except ScenarioFeasibilityError as exc:
            return "infeasible", "; ".join(exc.problems)
        except (ValidationError, ValueError) as exc:
            return "invalid", str(exc).splitlines()[0]
        return None


# Emergency braking: the lead, at the ego's speed, brakes hard to a standstill.


def _build_emergency_braking(
    p: Parameters, controller: ControllerParameters, seed: int, name: str
) -> ScenarioConfig:
    return builders.emergency_braking(
        controller,
        ego_speed_mps=p["ego_speed_mps"],
        lead_speed_mps=p["ego_speed_mps"],
        set_speed_mps=p["ego_speed_mps"],
        initial_gap_m=p["initial_gap_m"],
        braking_start_s=p["braking_start_s"],
        lead_deceleration_mps2=p["lead_deceleration_mps2"],
        seed=seed,
        name=name,
    )


# Cut-in: a slower vehicle in lane 1 changes into the ego lane, then slows further.

CUT_IN_MIN_GAP_AT_LANE_CHANGE_M: Final = 5.0
"""The cutting-in vehicle must still be this far ahead when its lane change starts,
assuming the ego keeps its speed; otherwise it would cut in behind the ego."""

CUT_IN_MIN_FINAL_SPEED_MPS: Final = 3.0
CUT_IN_DURATION_S: Final = 20.0


def _cut_in_speed(p: Parameters) -> float:
    return round(p["ego_speed_mps"] - p["speed_difference_mps"], 1)


def _cut_in_times(p: Parameters) -> tuple[float, float]:
    end_s = p["lane_change_start_s"] + p["lane_change_duration_s"]
    return end_s, round(end_s + p["slow_down_delay_s"], 1)


def _build_cut_in(
    p: Parameters, controller: ControllerParameters, seed: int, name: str
) -> ScenarioConfig:
    cut_in_speed_mps = _cut_in_speed(p)
    _, slow_down_start_s = _cut_in_times(p)
    return builders.cut_in(
        controller,
        ego_speed_mps=p["ego_speed_mps"],
        set_speed_mps=p["ego_speed_mps"],
        cut_in_speed_mps=cut_in_speed_mps,
        initial_gap_m=p["initial_gap_m"],
        lane_change_start_s=p["lane_change_start_s"],
        lane_change_duration_s=p["lane_change_duration_s"],
        slow_down_start_s=slow_down_start_s,
        final_cut_in_speed_mps=round(cut_in_speed_mps - p["slow_down_mps"], 1),
        slow_down_rate_mps2=p["slow_down_rate_mps2"],
        duration_s=CUT_IN_DURATION_S,
        seed=seed,
        name=name,
    )


def _cut_in_ahead(p: Parameters) -> str | None:
    gap_m = p["initial_gap_m"] - p["speed_difference_mps"] * p["lane_change_start_s"]
    if gap_m < CUT_IN_MIN_GAP_AT_LANE_CHANGE_M:
        return f"the vehicle would be only {gap_m:.1f} m ahead when its lane change starts"
    return None


def _cut_in_speeds(p: Parameters) -> str | None:
    final_mps = _cut_in_speed(p) - p["slow_down_mps"]
    if final_mps < CUT_IN_MIN_FINAL_SPEED_MPS:
        return f"final speed {final_mps:.1f} m/s is below {CUT_IN_MIN_FINAL_SPEED_MPS} m/s"
    return None


def _cut_in_timing(p: Parameters) -> str | None:
    _, slow_down_start_s = _cut_in_times(p)
    if slow_down_start_s >= CUT_IN_DURATION_S - 2.0:
        return "the slow-down would start in the last 2 s of the scenario"
    return None


# Stop-and-go: the lead stops and pulls away twice.

STOP_AND_GO_DURATION_S: Final = 40.0
STOP_AND_GO_SET_SPEED_MPS: Final = 15.0


def _ceil_tenth(value: float) -> float:
    return math.ceil(round(value * 10.0, 6)) / 10.0


def _stop_and_go_cycles(p: Parameters) -> tuple[builders.StopAndGoCycle, ...]:
    """Two stops; each speed change finishes before the next starts."""
    stop_1 = p["first_stop_s"]
    resume_1 = _ceil_tenth(
        stop_1 + p["ego_speed_mps"] / p["lead_deceleration_mps2"] + p["standstill_s"]
    )
    stop_2 = _ceil_tenth(
        resume_1 + p["resume_speed_mps"] / p["lead_acceleration_mps2"] + p["cruise_s"]
    )
    resume_2 = _ceil_tenth(
        stop_2 + p["resume_speed_mps"] / p["lead_deceleration_mps2"] + p["standstill_s"]
    )
    speed = p["resume_speed_mps"]
    return (
        builders.StopAndGoCycle(
            stop_start_s=stop_1, resume_start_s=resume_1, resume_speed_mps=speed
        ),
        builders.StopAndGoCycle(
            stop_start_s=stop_2, resume_start_s=resume_2, resume_speed_mps=speed
        ),
    )


def _build_stop_and_go(
    p: Parameters, controller: ControllerParameters, seed: int, name: str
) -> ScenarioConfig:
    return builders.stop_and_go(
        controller,
        ego_speed_mps=p["ego_speed_mps"],
        lead_speed_mps=p["ego_speed_mps"],
        initial_gap_m=p["initial_gap_m"],
        cycles=_stop_and_go_cycles(p),
        lead_deceleration_mps2=p["lead_deceleration_mps2"],
        lead_acceleration_mps2=p["lead_acceleration_mps2"],
        set_speed_mps=STOP_AND_GO_SET_SPEED_MPS,
        duration_s=STOP_AND_GO_DURATION_S,
        seed=seed,
        name=name,
    )


def _stop_and_go_timing(p: Parameters) -> str | None:
    last = _stop_and_go_cycles(p)[-1]
    if last.resume_start_s > STOP_AND_GO_DURATION_S - 3.0:
        return f"the second resume at {last.resume_start_s:g} s is too late"
    return None


PARAMETER_SPACES: Final[dict[ScenarioType, ParameterSpace]] = {
    ScenarioType.EMERGENCY_BRAKING: ParameterSpace(
        scenario_type=ScenarioType.EMERGENCY_BRAKING,
        ranges=(
            ParameterRange("ego_speed_mps", 18.0, 32.0),
            ParameterRange("initial_gap_m", 25.0, 70.0),
            ParameterRange("braking_start_s", 3.0, 8.0),
            ParameterRange("lead_deceleration_mps2", 4.0, 9.0),
        ),
        build=_build_emergency_braking,
    ),
    ScenarioType.CUT_IN: ParameterSpace(
        scenario_type=ScenarioType.CUT_IN,
        ranges=(
            ParameterRange("ego_speed_mps", 18.0, 30.0),
            ParameterRange("speed_difference_mps", 1.0, 8.0),
            ParameterRange("initial_gap_m", 10.0, 45.0),
            ParameterRange("lane_change_start_s", 2.0, 6.0),
            ParameterRange("lane_change_duration_s", 2.0, 4.0),
            ParameterRange("slow_down_delay_s", 0.5, 4.0),
            ParameterRange("slow_down_mps", 1.0, 6.0),
            ParameterRange("slow_down_rate_mps2", 1.0, 3.0),
        ),
        build=_build_cut_in,
        constraints=(_cut_in_ahead, _cut_in_speeds, _cut_in_timing),
    ),
    ScenarioType.STOP_AND_GO: ParameterSpace(
        scenario_type=ScenarioType.STOP_AND_GO,
        ranges=(
            ParameterRange("ego_speed_mps", 8.0, 14.0),
            ParameterRange("initial_gap_m", 10.0, 30.0),
            ParameterRange("first_stop_s", 2.0, 5.0),
            ParameterRange("lead_deceleration_mps2", 1.5, 3.5),
            ParameterRange("lead_acceleration_mps2", 1.0, 2.0),
            ParameterRange("standstill_s", 2.0, 6.0),
            ParameterRange("resume_speed_mps", 6.0, 12.0),
            ParameterRange("cruise_s", 2.0, 6.0),
        ),
        build=_build_stop_and_go,
        constraints=(_stop_and_go_timing,),
    ),
}
"""The parameter space of each scenario type."""


def latin_hypercube(count: int, dimensions: int, rng: np.random.Generator) -> np.ndarray:
    """Return ``count`` points in the unit cube, one per stratum in every dimension.

    Column ``d`` is a random permutation of the strata ``0 .. count-1``, each shifted by
    a uniform offset inside its stratum and divided by ``count``.

    Raises:
        ValueError: If ``count`` or ``dimensions`` is below 1.
    """
    if count < 1 or dimensions < 1:
        raise ValueError("count and dimensions must be at least 1")
    points = np.empty((count, dimensions))
    for dimension in range(dimensions):
        points[:, dimension] = (rng.permutation(count) + rng.random(count)) / count
    return points


@dataclass(frozen=True)
class SamplingResult:
    """Accepted points of one scenario type, and what was rejected on the way.

    Attributes:
        scenario_type: The scenario type.
        method: How the points were drawn.
        points: The accepted parameter values, in draw order.
        rejected: Number of rejected candidates.
        rejection_reasons: Rejected candidates per category (see
            :meth:`ParameterSpace.rejection`).
    """

    scenario_type: ScenarioType
    method: SamplingMethod
    points: tuple[dict[str, float], ...]
    rejected: int = 0
    rejection_reasons: dict[str, int] = field(default_factory=dict)


def _random_accepted(
    space: ParameterSpace,
    controller: ControllerParameters,
    rng: np.random.Generator,
    reasons: Counter[str],
) -> dict[str, float]:
    for _ in range(MAX_ATTEMPTS_PER_POINT):
        candidate = space.point(list(rng.random(len(space.ranges))))
        rejection = space.rejection(candidate, controller)
        if rejection is None:
            return candidate
        reasons[rejection[0]] += 1
    raise ValueError(
        f"no acceptable {space.scenario_type.value} point in {MAX_ATTEMPTS_PER_POINT} draws"
    )


def sample_parameters(
    scenario_type: ScenarioType,
    count: int,
    rng: np.random.Generator,
    controller: ControllerParameters,
    method: SamplingMethod = SamplingMethod.LATIN_HYPERCUBE,
) -> SamplingResult:
    """Draw ``count`` accepted parameter points of ``scenario_type``.

    Args:
        scenario_type: Scenario type to sample.
        count: Number of points.
        rng: Seeded generator; the only source of randomness.
        controller: Controller tuning used when building candidates.
        method: Latin hypercube or random sampling.

    Raises:
        ValueError: If ``count`` is below 1 or the space is too constrained.
    """
    if count < 1:
        raise ValueError("count must be at least 1")
    space = PARAMETER_SPACES[scenario_type]
    reasons: Counter[str] = Counter()
    accepted: list[dict[str, float]] = []
    if method is SamplingMethod.LATIN_HYPERCUBE:
        for units in latin_hypercube(count, len(space.ranges), rng):
            candidate = space.point(list(units))
            rejection = space.rejection(candidate, controller)
            if rejection is None:
                accepted.append(candidate)
            else:
                reasons[rejection[0]] += 1
                accepted.append(_random_accepted(space, controller, rng, reasons))
    else:
        accepted = [_random_accepted(space, controller, rng, reasons) for _ in range(count)]
    return SamplingResult(
        scenario_type=scenario_type,
        method=method,
        points=tuple(accepted),
        rejected=sum(reasons.values()),
        rejection_reasons=dict(sorted(reasons.items())),
    )


def perturb(
    scenario_type: ScenarioType,
    parameters: Parameters,
    jitter_percent: int,
    rng: np.random.Generator,
    controller: ControllerParameters,
) -> dict[str, float]:
    """Return an accepted variant of ``parameters``.

    Each parameter moves by a uniform amount of at most ``jitter_percent`` of its range,
    and is clipped to the range. Candidates are drawn until one is accepted.

    Raises:
        ValueError: If no accepted variant is found.
    """
    space = PARAMETER_SPACES[scenario_type]
    fraction = jitter_percent / 100.0
    for _ in range(MAX_ATTEMPTS_PER_POINT):
        candidate = {
            r.name: r.value_at(
                (parameters[r.name] - r.low) / (r.high - r.low) + rng.uniform(-fraction, fraction)
            )
            for r in space.ranges
        }
        if space.rejection(candidate, controller) is None:
            return candidate
    raise ValueError(f"no acceptable variant of a {scenario_type.value} point")


def base_scenario(
    scenario_type: ScenarioType, parameters: Parameters, method: SamplingMethod
) -> BaseScenario:
    """Return the public record of a sampled point, with its identifier.

    The identifier depends only on the scenario type and the parameter values, so the
    same point always gets the same identifier, whichever dataset drew it.
    """
    values = dict(sorted(parameters.items()))
    text = scenario_type.value + "|" + "|".join(f"{k}={v!r}" for k, v in values.items())
    return BaseScenario(
        base_scenario_id=f"{TYPE_CODES[scenario_type]}_{sha256_hex(text)[:12]}",
        scenario_type=scenario_type,
        sampling_method=method,
        parameters=values,
    )


def build_scenario(
    scenario_type: ScenarioType,
    parameters: Parameters,
    controller: ControllerParameters,
    *,
    seed: int,
    name: str,
) -> ScenarioConfig:
    """Build the scenario of an accepted point.

    Raises:
        pydantic.ValidationError: If the point gives an invalid scenario.
        ScenarioFeasibilityError: If it is not feasible.
    """
    return PARAMETER_SPACES[scenario_type].build(parameters, controller, seed, name)


__all__ = [
    "PARAMETER_SPACES",
    "TYPE_CODES",
    "ParameterRange",
    "ParameterSpace",
    "SamplingResult",
    "base_scenario",
    "build_scenario",
    "latin_hypercube",
    "perturb",
    "sample_parameters",
]
