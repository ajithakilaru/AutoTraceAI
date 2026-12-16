"""Software interfaces between the components of AutoTrace AI.

The interfaces are ``typing.Protocol`` classes: an implementation satisfies one by
having the right methods, without inheriting from it.

* :mod:`autotrace_ai.interfaces.blind` uses public schemas only.
* :mod:`autotrace_ai.interfaces.execution` also uses ground truth.

This package imports nothing itself, so that importing the blind interfaces never
loads ground-truth code.
"""
