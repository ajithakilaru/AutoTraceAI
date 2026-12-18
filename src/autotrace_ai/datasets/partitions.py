"""Grouped partitions: development, validation and held-out evaluation.

Partitions are assigned per *base scenario*, never per run. Every variant, seed, fault
and intervention of a base scenario therefore lands in the same partition, and no
near-duplicate of an evaluation scenario can be seen during development.

Within each scenario type, base scenarios are shuffled by a seeded generator and split
by the largest-remainder method, so that each type is spread over the partitions in
the configured proportions as far as whole numbers allow.
"""

import math
from collections.abc import Mapping, Sequence

import numpy as np

from autotrace_ai.schemas.dataset import BaseScenario, PartitionName


def partition_sizes(count: int, percents: Mapping[PartitionName, int]) -> dict[PartitionName, int]:
    """Split ``count`` items in the given percentages, by the largest-remainder method.

    Ties in the remainder go to the partition listed first in :class:`PartitionName`.
    A partition with a non-zero share then receives at least one item whenever there
    are enough items for every such partition; the item is taken from the largest
    partition. So a small dataset still has a non-empty held-out partition.

    Raises:
        ValueError: If the percentages do not add up to 100.
    """
    if sum(percents.values()) != 100:
        raise ValueError("the percentages must add up to 100")
    quotas = {name: count * percents.get(name, 0) / 100 for name in PartitionName}
    sizes = {name: math.floor(quota) for name, quota in quotas.items()}
    order = sorted(
        PartitionName,
        key=lambda name: (-(quotas[name] - sizes[name]), list(PartitionName).index(name)),
    )
    for name in order[: count - sum(sizes.values())]:
        sizes[name] += 1
    wanted = [name for name in PartitionName if percents.get(name, 0) > 0]
    if count >= len(wanted):
        for name in wanted:
            if sizes[name] == 0:
                largest = max(PartitionName, key=lambda other: sizes[other])
                sizes[largest] -= 1
                sizes[name] += 1
    return sizes


def assign_partitions(
    bases: Sequence[BaseScenario],
    percents: Mapping[PartitionName, int],
    rng: np.random.Generator,
) -> dict[str, PartitionName]:
    """Return the partition of every base scenario.

    Args:
        bases: The base scenarios; identifiers must be unique.
        percents: Share of each partition, adding up to 100.
        rng: Seeded generator for the shuffle.

    Raises:
        ValueError: If identifiers repeat or the percentages do not add up to 100.
    """
    ids = [base.base_scenario_id for base in bases]
    if len(set(ids)) != len(ids):
        raise ValueError("base scenario identifiers must be unique")
    assignment: dict[str, PartitionName] = {}
    for scenario_type in sorted({base.scenario_type for base in bases}):
        members = sorted(b.base_scenario_id for b in bases if b.scenario_type is scenario_type)
        shuffled = [members[i] for i in rng.permutation(len(members))]
        position = 0
        for name, size in partition_sizes(len(members), percents).items():
            for base_id in shuffled[position : position + size]:
                assignment[base_id] = name
            position += size
    return assignment
