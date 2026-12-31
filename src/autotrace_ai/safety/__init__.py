"""Deterministic safety metrics and run verdicts, independent of ML and LLMs.

The safety oracle reads true kinematics and never a fault label. Modules:

* :mod:`autotrace_ai.safety.geometry`: footprints, bumper-to-bumper clearance, path
  membership and the ego's target.
* :mod:`autotrace_ai.safety.series`: the columns the metrics use, and the checks that
  decide whether a run can be judged at all.
* :mod:`autotrace_ai.safety.metrics`: the metric definitions.
* :mod:`autotrace_ai.safety.requirements`: judging one requirement.
* :mod:`autotrace_ai.safety.evaluator`: ``SafetyEvaluator`` and ``evaluate_run``, which
  assign pass, fail or invalid.
* :mod:`autotrace_ai.safety.signature`: the public failure signature of a failed run.
* :mod:`autotrace_ai.safety.report`: Markdown tables of metrics for reports.

Every threshold is a project-specific research assumption; see
``docs/safety_metrics.md``. This package imports nothing from ``autotrace_ai.faults`` or
``autotrace_ai.ground_truth.faults`` and no ML or LLM library;
``tests/integration/test_boundary.py`` checks both.
"""
