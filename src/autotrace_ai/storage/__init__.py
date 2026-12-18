"""Experiment storage: DuckDB catalogs and Parquet files, public and private apart.

* :mod:`autotrace_ai.storage.layout`: where a store keeps its files.
* :mod:`autotrace_ai.storage.public`: the public catalog and telemetry, the only half
  a blind diagnosis may open.
* :mod:`autotrace_ai.storage.private`: fault labels, true kinematics, safety
  evaluations, dataset plans and pairs. Execution layer and offline scoring only.
* :mod:`autotrace_ai.storage.columns` and :mod:`autotrace_ai.storage.parquet`: flat
  Parquet columns for the schema models, and atomic file writes.

This package re-exports nothing, so that importing the public store never loads
ground truth. The table definitions are documented in ``docs/datasets.md``.
"""
