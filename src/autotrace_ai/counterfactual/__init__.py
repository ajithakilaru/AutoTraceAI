"""Blind counterfactual investigation of a failed run.

The investigation reproduces the failure, states hypotheses from public telemetry, asks
an execution service to repair components in the unchanged scenario, and derives a status
for each hypothesis from the runs by a fixed rule.

* :mod:`autotrace_ai.counterfactual.hypotheses`: candidate mechanisms from telemetry.
* :mod:`autotrace_ai.counterfactual.environment`: easier scenarios, as a contrast.
* :mod:`autotrace_ai.counterfactual.strategies`: the order of the tests.
* :mod:`autotrace_ai.counterfactual.engine`: the investigation itself.
* :mod:`autotrace_ai.counterfactual.report`: the public Markdown report.

Nothing here can see which fault was injected, or whether one was. The hidden
configuration stays behind :class:`autotrace_ai.interfaces.blind.CounterfactualSimulator`.
"""
