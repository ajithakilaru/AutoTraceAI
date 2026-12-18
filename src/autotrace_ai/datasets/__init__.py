"""Synthetic dataset generation: plans, execution, partitions, validation and summaries.

* :mod:`autotrace_ai.datasets.plan`: the plan of a dataset recipe: base scenarios,
  variants, faults, pairs, run keys, run identifiers and execution order.
* :mod:`autotrace_ai.datasets.partitions`: grouped development, validation and
  held-out evaluation partitions by base scenario.
* :mod:`autotrace_ai.datasets.runner`: registration, resumable execution and the
  dataset manifest.
* :mod:`autotrace_ai.datasets.validation`: integrity checks of a stored dataset.
* :mod:`autotrace_ai.datasets.summary`: summary statistics and runtime estimates.

This package belongs to the execution layer: it draws faults and reads fault labels.
Blind components read datasets through :class:`autotrace_ai.storage.public.PublicStore`.
"""
