"""Telemetry recording: run metadata, the fixed-rate telemetry table and trace plots.

* :mod:`autotrace_ai.telemetry.metadata`: run metadata with dependency versions, and
  the public :class:`~autotrace_ai.schemas.SimulationResult` of a run.
* :mod:`autotrace_ai.telemetry.recording`: consistency checks of a run's records and
  the :class:`~autotrace_ai.ground_truth.TelemetryTable`, one row per control step.
* :mod:`autotrace_ai.telemetry.plots`: plots of a telemetry table with its safety
  evaluation.

The table holds true and observed signals side by side and is therefore ground truth.
Runs are written to disk by :mod:`autotrace_ai.storage` (see ``docs/datasets.md``).
"""
