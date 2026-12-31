"""Streamlit and Plotly dashboard for runs, experiments and findings (``docs/dashboard.md``).

The package is blind: it reads the public half of a store and asks for experiments through
the :class:`~autotrace_ai.dashboard.services.Workbench` protocol. The implementation, which
holds hidden setups, is :mod:`autotrace_ai.faults.dashboard`; the application is started
from :mod:`autotrace_ai.faults.dashboard_app`. Nothing here computes a safety metric.
"""
