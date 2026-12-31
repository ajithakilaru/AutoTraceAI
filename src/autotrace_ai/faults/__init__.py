"""Fault injection and experiment execution. Part of the simulation execution layer.

The faults are synthetic research constructs (F01 braking response delay, F02 distance
observation bias, F03 relative velocity observation delay; F00 is nominal operation).
They are simple, parametric perturbations for creating diagnosable failures in
simulation, not models of real component failures.

* :mod:`autotrace_ai.faults.buffers`: the time-indexed delay line of the delay faults.
* :mod:`autotrace_ai.faults.mechanisms`: one mechanism per vehicle component.
* :mod:`autotrace_ai.faults.injector`: ``SyntheticFaultInjector``, the
  ``FaultInjector`` of the execution loop, with component interventions.
* :mod:`autotrace_ai.faults.experiment`: single and paired runs with their hidden
  labels, and the observed comparison of a pair.

This package reads hidden fault configurations. Blind components must not import it;
``tests/integration/test_boundary.py`` enforces that. See ``docs/faults.md``.
"""
