"""The safety configuration files agree with the code."""

from autotrace_ai.schemas import RequirementSet, SafetyEvaluationConfig, SafetyMetric, load_json
from tests.conftest import REPO_ROOT

SAFETY_DIR = REPO_ROOT / "configs" / "safety"


def test_eval_v1_file_matches_the_built_in_defaults() -> None:
    assert load_json(SAFETY_DIR / "eval_v1.json", SafetyEvaluationConfig) == (
        SafetyEvaluationConfig()
    )


def test_extended_requirement_set_loads_and_uses_new_metrics() -> None:
    requirements = load_json(SAFETY_DIR / "requirements_extended.json", RequirementSet)
    metrics = {requirement.metric for requirement in requirements.requirements}
    assert SafetyMetric.MAX_BRAKE_RESPONSE_TIME in metrics
    assert SafetyMetric.MAX_TIME_BELOW_CRITICAL_TTC in metrics


def test_every_safety_file_is_known() -> None:
    assert sorted(path.name for path in SAFETY_DIR.glob("*.json")) == [
        "eval_v1.json",
        "requirements_extended.json",
    ]
