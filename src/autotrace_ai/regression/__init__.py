"""Regression tests from minimized failures (``docs/regression.md``).

Cases are JSON definitions. The runner executes them with two versions of the driving
software through :class:`~autotrace_ai.interfaces.blind.SystemRunner` and classifies what
changed. Nothing here reads an injected fault or true kinematics.
"""
