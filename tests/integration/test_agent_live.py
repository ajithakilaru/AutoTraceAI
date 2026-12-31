"""One small investigation with a real language model. Costs money, so it is off by default.

    AUTOTRACE_LIVE_LLM_TESTS=1 uv run --env-file .env pytest tests/integration/test_agent_live.py

An API key alone does not switch it on.
"""

import os
from datetime import UTC, datetime
from pathlib import Path

import pytest

from autotrace_ai.agents.graph import InvestigationWorkflow
from autotrace_ai.agents.llm_policy import LlmPolicy
from autotrace_ai.agents.provider import OpenRouterModel
from autotrace_ai.agents.settings import llm_settings
from autotrace_ai.agents.tools import Toolbox
from autotrace_ai.faults.agent import HiddenStoreSimulators
from autotrace_ai.schemas.agent import AgentConfig, AgentRecord, InvestigationStatus, ToolName
from autotrace_ai.simulation.highway_env_backend import HighwayEnvBackend
from tests.conftest import REPO_ROOT

pytestmark = [
    pytest.mark.live,
    pytest.mark.skipif(
        os.environ.get("AUTOTRACE_LIVE_LLM_TESTS") != "1",
        reason="calls a paid service; set AUTOTRACE_LIVE_LLM_TESTS=1 and the LLM variables",
    ),
]
RUN = "r08446d99f3c43f7dd5cd"


def ask(request: str) -> AgentRecord:
    store, now = REPO_ROOT / "datasets" / "sample", datetime.now(UTC)
    with HighwayEnvBackend() as backend:
        toolbox = Toolbox(
            store,
            HiddenStoreSimulators(store, backend),
            AgentConfig(max_simulations=6, fall_back_to_rules=False),
            regression_dir=Path("none"),
            created_at_utc=now,
        )
        policy = LlmPolicy(OpenRouterModel(llm_settings(os.environ)))
        workflow = InvestigationWorkflow(toolbox, policy, lambda _: False)
        return workflow.run(request, created_at_utc=now)


def test_a_real_model_describes_a_run() -> None:
    record = ask(f"What is the verdict of run {RUN}?")
    assert record.status is InvestigationStatus.COMPLETED, record.notices
    assert record.usage is not None and record.usage.calls >= 3


def test_a_real_model_investigates_a_run() -> None:
    record = ask(f"Would {RUN} still have failed with a perfect distance sensor?")
    assert record.status is not InvestigationStatus.PROVIDER_FAILED, record.notices
    assert ToolName.RUN_COUNTERFACTUAL in {r.call.tool for r in record.tool_results}
