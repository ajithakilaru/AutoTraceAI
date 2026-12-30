"""Rounding of numerical parameters: a bounded search that is separate from the reduction.

A number with fewer significant digits is easier to read and to reason about. For every
number the coarsest rounding within a fixed distance is tried first. Each attempt has fewer
digits than the current value, so the search ends. Validity and feasibility are checked, and
the failure must be preserved, exactly as for a removal.
"""

from collections.abc import Collection
from decimal import Decimal
from typing import Final

from autotrace_ai.minimization.reductions import event_element
from autotrace_ai.schemas.base import unit_of
from autotrace_ai.schemas.scenario import ScenarioConfig

MAX_SHIFT: Final = {"m": 5.0, "m/s": 1.0, "s": 0.5, "m/s²": 0.5}
"""Largest change of a number by its unit. Project-specific research assumptions."""

_ACTOR_FIELDS: Final = ("initial_position_m", "initial_speed_mps")
_EVENT_FIELDS: Final = ("start_time_s", "target_speed_mps", "acceleration_mps2", "duration_s")


def significant_digits(value: float) -> int:
    """Return the number of significant digits in the shortest text of ``value``."""
    return len(Decimal(repr(value)).normalize().as_tuple().digits)


def roundings(value: float, unit: str) -> tuple[float, ...]:
    """Return the simpler values close enough to ``value``, the simplest first."""
    found: list[float] = []
    for digits in range(1, significant_digits(value)):
        rounded = float(f"{value:.{digits - 1}e}")
        if rounded not in found and abs(rounded - value) <= MAX_SHIFT[unit]:
            found.append(rounded)
    return tuple(found)


def parameters(
    original: ScenarioConfig, removed: Collection[str]
) -> list[tuple[str, str, float, tuple[float, ...]]]:
    """Return element, field, value and roundings of every number of the remaining traffic."""
    sources = [(f"actor:{a.actor_id}", a.vehicle, _ACTOR_FIELDS) for a in original.actors]
    sources += [(event_element(e), e, _EVENT_FIELDS) for e in original.events]  # type: ignore[misc]
    found = []
    for element, model, names in sources:
        if element in removed:
            continue
        for name in names:
            value = getattr(model, name, None)
            unit = unit_of(name)
            if value is None or unit is None:
                continue
            simpler = roundings(value, unit)
            if simpler:
                found.append((element, name, float(value), simpler))
    return found
