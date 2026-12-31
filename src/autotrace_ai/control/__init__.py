"""Simplified ACC and AEB controller for research simulation.

The controller was developed independently for this project from textbook control
laws. It is a simulation-only test subject for failure analysis: it is not
production driving software, it has had no safety engineering applied, and it makes
no claim to satisfy ISO 26262, ISO 15622, ISO 22839, UN R152 or any other standard.

Modules:

* :mod:`~autotrace_ai.control.lead`: the lead-vehicle inputs and their plausibility check.
* :mod:`~autotrace_ai.control.acc`: the adaptive cruise control law.
* :mod:`~autotrace_ai.control.aeb`: the autonomous emergency braking supervisor.
* :mod:`~autotrace_ai.control.limits`: acceleration, braking and jerk constraints.
* :mod:`~autotrace_ai.control.controller`: states, transitions and arbitration.

The controller sees only the :class:`~autotrace_ai.schemas.VehicleObservation` it is
given. It never reads true simulator state or the scenario's scripted events, and this
package must not import ground truth (``tests/integration/test_boundary.py`` checks this).
Equations and parameters: ``docs/controllers.md``.
"""
