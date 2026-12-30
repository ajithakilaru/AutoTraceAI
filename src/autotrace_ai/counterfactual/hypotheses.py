"""Candidate failure mechanisms of one failed run, from its public telemetry.

Each component has a few indicators that its malfunction should raise. An indicator at its
threshold gives a suspicion of 0.5. The suspicion only orders the tests: every component
is always a hypothesis, because an unremarkable indicator does not clear a component. A
constant distance bias, for example, leaves the rate of the observed gap untouched.

The thresholds are project-specific research assumptions for this simulator, whose
actuation and sensing are ideal unless something malfunctions.
"""

from typing import Final

import numpy as np

from autotrace_ai.ml.features import restricted_features
from autotrace_ai.ml.signals import RunSignals, signals_from_result
from autotrace_ai.schemas.intervention import Component
from autotrace_ai.schemas.investigation import Hypothesis, HypothesisKind, TelemetryIndicator
from autotrace_ai.schemas.telemetry import SimulationResult

OBSERVED_GAP_AT_COLLISION: Final = "observed_gap_at_collision_m"

THRESHOLDS: Final[dict[Component, tuple[tuple[str, float, str], ...]]] = {
    Component.BRAKE_ACTUATION: (
        # Commanded and measured braking agree up to rounding with ideal actuation.
        ("brake_command_residual_rms_mps2", 0.5, "m/s^2"),
        # One control period (0.1 s) is normal.
        ("brake_response_delay_s", 0.3, "s"),
    ),
    Component.DISTANCE_SENSING: (
        # Vehicles that touch have no gap left; a sensor that still reports one is wrong.
        (OBSERVED_GAP_AT_COLLISION, 1.0, "m"),
        # A jump of the observed gap that the observed relative speed does not explain.
        ("distance_rate_residual_max_abs_mps", 20.0, "m/s"),
    ),
    Component.RELATIVE_SPEED_SENSING: (
        ("relative_speed_lag_s", 0.3, "s"),
        ("distance_rate_residual_median_abs_mps", 0.5, "m/s"),
    ),
}
"""Indicator, threshold and unit per component."""

_NAMES: Final = {
    Component.BRAKE_ACTUATION: "the braking response",
    Component.DISTANCE_SENSING: "the distance observation",
    Component.RELATIVE_SPEED_SENSING: "the relative speed observation",
}


def _observed_gap_at_collision(result: SimulationResult, signals: RunSignals) -> float:
    """Return the last observed gap of a run that ended in a rear-end contact, else NaN.

    A gap is only expected to vanish in a rear-end collision. With a side contact, for
    example during a cut-in, the sensed lead may be another vehicle; this indicator is
    then misleading, which only costs test order.
    """
    return float("nan") if result.collision_time_s is None else float(signals.lead_distance_m[-1])


def telemetry_indicators(
    result: SimulationResult, control_period_s: float
) -> dict[Component, tuple[TelemetryIndicator, ...]]:
    """Return the indicators of every component for one run."""
    signals = signals_from_result(result)
    values = restricted_features(signals, None, control_period_s)
    values[OBSERVED_GAP_AT_COLLISION] = _observed_gap_at_collision(result, signals)
    return {
        component: tuple(
            TelemetryIndicator(
                name=name,
                value=values[name] if np.isfinite(values[name]) else None,
                threshold=threshold,
                unit=unit,
            )
            for name, threshold, unit in rules
        )
        for component, rules in THRESHOLDS.items()
    }


def _suspicion(indicators: tuple[TelemetryIndicator, ...]) -> float:
    ratios = [max(i.value, 0.0) / i.threshold for i in indicators if i.value is not None]
    strongest = max(ratios, default=0.0)
    return round(strongest / (1.0 + strongest), 6)


def generate_hypotheses(
    result: SimulationResult, control_period_s: float, *, scenario_difficulty: bool = True
) -> tuple[Hypothesis, ...]:
    """Return one hypothesis per component, most suspicious first, then the scenario itself.

    Args:
        result: Public record of the failed run.
        control_period_s: Control period of its scenario.
        scenario_difficulty: Whether to add the hypothesis that no component is needed to
            explain the failure.
    """
    indicators = telemetry_indicators(result, control_period_s)
    suspicion = {component: _suspicion(items) for component, items in indicators.items()}
    ranked = sorted(Component, key=lambda c: (-suspicion[c], c))
    hypotheses = [
        Hypothesis(
            hypothesis_id=f"h{number}",
            kind=HypothesisKind.COMPONENT,
            components=(component,),
            statement=f"A malfunction of {_NAMES[component]} may have contributed to the failure.",
            suspicion=suspicion[component],
            indicators=indicators[component],
        )
        for number, component in enumerate(ranked, start=1)
    ]
    if scenario_difficulty:
        hypotheses.append(
            Hypothesis(
                hypothesis_id=f"h{len(hypotheses) + 1}",
                kind=HypothesisKind.SCENARIO_DIFFICULTY,
                components=(),
                statement="The scenario may fail even when every component behaves nominally.",
                suspicion=round(1.0 - max(suspicion.values()), 6),
            )
        )
    return tuple(hypotheses)


def pair_hypotheses(singles: tuple[Hypothesis, ...], first_number: int) -> tuple[Hypothesis, ...]:
    """Return a hypothesis for every pair of the given component hypotheses."""
    components = {h.components[0]: h for h in singles if h.kind is HypothesisKind.COMPONENT}
    ordered = sorted(components)
    pairs = [(a, b) for i, a in enumerate(ordered) for b in ordered[i + 1 :]]
    strength = {(a, b): min(components[a].suspicion, components[b].suspicion) for a, b in pairs}
    pairs.sort(key=lambda pair: (-strength[pair], pair))
    return tuple(
        Hypothesis(
            hypothesis_id=f"h{number}",
            kind=HypothesisKind.COMPONENT_PAIR,
            components=pair,
            statement=f"Malfunctions of {_NAMES[pair[0]]} and {_NAMES[pair[1]]} may have "
            "contributed jointly, so that repairing only one does not remove the failure.",
            suspicion=strength[pair],
        )
        for number, pair in enumerate(pairs, start=first_number)
    )
