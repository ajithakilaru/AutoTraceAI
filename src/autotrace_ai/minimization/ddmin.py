"""The minimizing Delta Debugging algorithm, ``ddmin``.

After Zeller and Hildebrandt, "Simplifying and Isolating Failure-Inducing Input", IEEE
Transactions on Software Engineering 28(2), 2002. Hierarchical use, coarse groups first,
follows the idea of Misherghi and Su, "HDD: Hierarchical Delta Debugging", ICSE 2006.
"""

import itertools
from collections.abc import Callable, Sequence
from typing import TypeVar

T = TypeVar("T")


def ddmin(items: Sequence[T], preserves: Callable[[list[T]], bool]) -> list[T]:
    """Return a subset of ``items`` from which no single item can be removed.

    The search first tries to keep nothing, then halves, then ever smaller parts and their
    complements. ``preserves`` must hold for all ``items``.

    Args:
        items: The candidates for removal.
        preserves: Whether the failure is preserved if only the given items are kept.
    """
    kept = list(items)
    if not kept or preserves([]):
        return []
    parts = 2
    while len(kept) >= 2:
        parts = min(parts, len(kept))
        bounds = [len(kept) * i // parts for i in range(parts + 1)]
        ranges = list(itertools.pairwise(bounds))
        for low, high in ranges:
            if preserves(kept[low:high]):
                kept, parts = kept[low:high], 2
                break
        else:
            # With two parts the complements are the parts themselves.
            for low, high in ranges if parts > 2 else ():
                if preserves(kept[:low] + kept[high:]):
                    kept, parts = kept[:low] + kept[high:], parts - 1
                    break
            else:
                if parts >= len(kept):
                    break
                parts *= 2
    return kept
