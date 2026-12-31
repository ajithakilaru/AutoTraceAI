"""The investigation agent behind the dashboard. Loaded when the first question is asked."""

import os
from datetime import UTC, datetime
from pathlib import Path

from autotrace_ai.agents.graph import InvestigationWorkflow
from autotrace_ai.agents.llm_policy import LlmPolicy
from autotrace_ai.agents.policy import AgentPolicy, DeterministicPolicy
from autotrace_ai.agents.provider import OpenRouterModel
from autotrace_ai.agents.settings import SettingsError, agent_config, llm_settings
from autotrace_ai.agents.tools import Toolbox
from autotrace_ai.dashboard.services import Approver, Progress, WorkbenchError
from autotrace_ai.faults.agent import (
    HiddenStoreSimulators,
    RunLoader,
    save_agent_investigation,
)
from autotrace_ai.schemas.agent import AgentConfig, AgentRecord, PolicyKind, ToolCall, ToolResult
from autotrace_ai.simulation.highway_env_backend import HighwayEnvBackend


class _ReportingToolbox(Toolbox):
    """Reports every tool call."""

    def __init__(
        self,
        store: Path,
        simulators: HiddenStoreSimulators,
        config: AgentConfig,
        progress: Progress,
        *,
        regression_dir: Path,
        created_at_utc: datetime,
    ) -> None:
        super().__init__(
            store,
            simulators,
            config,
            regression_dir=regression_dir,
            created_at_utc=created_at_utc,
        )
        self._progress = progress

    def call(self, call: ToolCall, *, approved: bool = False) -> ToolResult:
        """Run a tool call and report how it ended."""
        self._progress(
            f"{call.tool.value}: running", self.simulations_used, self.config.max_simulations
        )
        result = super().call(call, approved=approved)
        note = f", {result.simulations_used} simulations" if result.simulations_used else ""
        self._progress(
            f"{call.tool.value}: {result.status.value}{note}",
            self.simulations_used,
            self.config.max_simulations,
        )
        return result


def answer(
    store: Path,
    request: str,
    policy: PolicyKind,
    max_simulations: int,
    progress: Progress,
    approve: Approver,
    *,
    load: RunLoader,
    regression_dir: Path,
    output: Path,
) -> AgentRecord:
    """Answer a request and store the record below ``output``.

    Raises:
        WorkbenchError: If a setting of the agent is missing or invalid.
    """
    now = datetime.now(UTC)
    try:
        config = agent_config(os.environ, max_simulations=max_simulations)
        chooser: AgentPolicy = (
            DeterministicPolicy()
            if policy is PolicyKind.DETERMINISTIC
            else LlmPolicy(OpenRouterModel(llm_settings(os.environ)))
        )
    except SettingsError as exc:
        raise WorkbenchError(str(exc)) from exc
    with HighwayEnvBackend() as backend:
        simulators = HiddenStoreSimulators(store, backend, load=load)
        toolbox = _ReportingToolbox(
            store,
            simulators,
            config,
            progress,
            regression_dir=regression_dir,
            created_at_utc=now,
        )
        record = InvestigationWorkflow(toolbox, chooser, approve).run(request, created_at_utc=now)
    save_agent_investigation(output, record, toolbox, simulators)
    return record
