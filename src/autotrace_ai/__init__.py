"""AutoTrace AI: failure diagnosis and counterfactual validation for driving simulation.

The package is organised into subpackages with one responsibility each; see
``docs/architecture.md``. Only :mod:`autotrace_ai.config` is implemented so far.
"""

from importlib.metadata import version

__version__ = version("autotrace-ai")

__all__ = ["__version__"]
