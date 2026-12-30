"""Blind ML failure diagnosis: ranked component hypotheses from observable telemetry.

:mod:`autotrace_ai.diagnosis.ranking` applies a trained model or the label-free baseline to
the restricted features. This package reads public data only. Models are trained by
:mod:`autotrace_ai.training`, which may read the fault labels of development runs, and are
handed over as plain numbers. Diagnoses are scored by :mod:`autotrace_ai.benchmarks`.
"""
