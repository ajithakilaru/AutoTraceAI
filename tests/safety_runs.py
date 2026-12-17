"""Cached HighwayEnv runs of the sample configurations, recorded for safety evaluation."""

import functools
from dataclasses import dataclass
from datetime import UTC, datetime

from autotrace_ai.faults.experiment import run_experiment
from autotrace_ai.ground_truth import ExperimentSpec, FaultConfig
from autotrace_ai.schemas import ScenarioConfig, SimulationResult, load_json, load_scenario
from autotrace_ai.simulation.highway_env_backend import HighwayEnvBackend
from autotrace_ai.simulation.runner import RunOutcome
from autotrace_ai.telemetry.metadata import experiment_metadata, simulation_result
from tests.conftest import FAULT_DIR, SCENARIO_DIR

FIXED_START = datetime(2026, 1, 1, tzinfo=UTC)


@dataclass(frozen=True)
class RecordedRun:
    """A run with its public record."""

    scenario: ScenarioConfig
    outcome: RunOutcome
    result: SimulationResult


@functools.cache
def recorded_run(scenario_name: str, fault_name: str = "nominal") -> RecordedRun:
    """Run a sample scenario with a sample fault file and return its records."""
    scenario = load_scenario(SCENARIO_DIR / f"{scenario_name}.json")
    fault = load_json(FAULT_DIR / f"{fault_name}.json", FaultConfig)
    with HighwayEnvBackend() as backend:
        run = run_experiment(
            ExperimentSpec(scenario=scenario, fault=fault), backend, run_id="run-a"
        )
        metadata = experiment_metadata(
            scenario,
            run_id="run-a",
            backend_name=backend.name,
            backend_version=backend.version,
            created_at_utc=FIXED_START,
        )
    return RecordedRun(scenario, run.outcome, simulation_result(run.outcome, metadata))
