"""Training of diagnosis models: the only ML code that may read fault labels.

It reads the labels of *development* runs and of no others (ADR-045). The result is a
``DiagnosisModel``, plain numbers that the blind :mod:`autotrace_ai.diagnosis` applies.
Not part of the blind side.
"""
