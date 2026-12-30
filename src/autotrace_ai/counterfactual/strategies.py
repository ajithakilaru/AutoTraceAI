"""Deterministic strategies: which open hypothesis to test next.

The strategy decides the order only. With enough budget both reach the same findings; the
order matters when the budget is short or the investigation stops at the first support.
"""

import random
from collections.abc import Sequence
from typing import Final, Protocol

from autotrace_ai.schemas.investigation import (
    Hypothesis,
    HypothesisKind,
    InvestigationConfig,
    InvestigationStrategy,
)

_KIND_ORDER: Final = list(HypothesisKind)


class Strategy(Protocol):
    """Chooses the next test."""

    def choose(self, open_hypotheses: Sequence[Hypothesis]) -> Hypothesis:
        """Return one of the open hypotheses, of which there is at least one."""
        ...


class RuleGuidedStrategy:
    """Components by falling suspicion, then pairs, then the scenario itself."""

    def choose(self, open_hypotheses: Sequence[Hypothesis]) -> Hypothesis:
        """Return the open hypothesis that the fixed order puts first."""
        return min(
            open_hypotheses,
            key=lambda h: (_KIND_ORDER.index(h.kind), -h.suspicion, h.components),
        )


class RandomStrategy:
    """Uniform random order from its own seeded generator."""

    def __init__(self, seed: int) -> None:
        self._random = random.Random(seed)

    def choose(self, open_hypotheses: Sequence[Hypothesis]) -> Hypothesis:
        """Return a random open hypothesis.

        The candidates are put in a fixed order first, so that telemetry-based ranking
        does not leak into the baseline.
        """
        ordered = sorted(open_hypotheses, key=lambda h: (_KIND_ORDER.index(h.kind), h.components))
        return ordered[self._random.randrange(len(ordered))]


def make_strategy(config: InvestigationConfig) -> Strategy:
    """Return the configured strategy."""
    if config.strategy is InvestigationStrategy.RANDOM:
        return RandomStrategy(config.strategy_seed)
    return RuleGuidedStrategy()
