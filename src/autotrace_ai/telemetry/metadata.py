"""Run metadata for reproducibility, and the public record of a finished run.

A run is reproducible from its scenario hash, which covers the seed, together with the
versions of the software that ran it. :func:`experiment_metadata` records both.
"""

import platform
from datetime import UTC, datetime
from importlib.metadata import PackageNotFoundError, version
from typing import Final

from autotrace_ai import __version__
from autotrace_ai.schemas.scenario import ScenarioConfig
from autotrace_ai.schemas.telemetry import ExperimentMetadata, SimulationResult
from autotrace_ai.simulation.runner import RunOutcome

RECORDED_DEPENDENCIES: Final = (
    "duckdb",
    "gymnasium",
    "highway-env",
    "matplotlib",
    "numpy",
    "pyarrow",
    "pydantic",
)
"""Installed distributions whose versions are recorded with every run. DuckDB and
pyarrow write the stored records; the others produce or validate them."""


def dependency_versions() -> dict[str, str]:
    """Return the Python version and the installed version of each recorded dependency."""
    versions = {"python": platform.python_version()}
    for name in RECORDED_DEPENDENCIES:
        try:
            versions[name] = version(name)
        except PackageNotFoundError:
            versions[name] = "not installed"
    return versions


def experiment_metadata(
    scenario: ScenarioConfig,
    *,
    run_id: str,
    backend_name: str,
    backend_version: str,
    created_at_utc: datetime | None = None,
) -> ExperimentMetadata:
    """Return the public metadata of a run of ``scenario``.

    Args:
        scenario: The scenario that is run.
        run_id: Opaque run identifier; it must not encode a fault.
        backend_name: Simulator name, for example from ``SimulationBackend.name``.
        backend_version: Simulator version.
        created_at_utc: Wall-clock start of the run; now if ``None``. It is not part of
            any hash, so it does not affect reproducibility.
    """
    return ExperimentMetadata(
        run_id=run_id,
        scenario_name=scenario.name,
        scenario_type=scenario.scenario_type,
        scenario_hash=scenario.scenario_hash(),
        seed=scenario.simulation.seed,
        backend_name=backend_name,
        backend_version=backend_version,
        autotrace_version=__version__,
        dependency_versions=dependency_versions(),
        created_at_utc=created_at_utc or datetime.now(UTC),
    )


def simulation_result(outcome: RunOutcome, metadata: ExperimentMetadata) -> SimulationResult:
    """Return the public record of ``outcome``: its metadata and public telemetry."""
    return SimulationResult(
        metadata=metadata,
        samples=outcome.samples,
        termination_reason=outcome.termination_reason,
        collision_time_s=outcome.collision_time_s,
    )
