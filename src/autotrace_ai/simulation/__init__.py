"""Scenario execution on HighwayEnv with simulation-only controllers.

Modules:

* :mod:`~autotrace_ai.simulation.highway_env_backend`: the HighwayEnv adapter, an
  implementation of :class:`~autotrace_ai.interfaces.execution.SimulationBackend`.
* :mod:`~autotrace_ai.simulation.observation`: an ideal, fault-free lead-vehicle sensor.
* :mod:`~autotrace_ai.simulation.controllers`: deterministic test controllers. They are
  simulation-only and are not production driving software.
* :mod:`~autotrace_ai.simulation.runner`: the closed loop of backend, sensor and controller.

This package imports nothing itself, so that importing it does not load the simulator.
"""

import os

# pygame, which HighwayEnv uses for rendering, prints a banner on import unless told not to.
os.environ.setdefault("PYGAME_HIDE_SUPPORT_PROMPT", "1")
