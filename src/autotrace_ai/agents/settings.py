"""Settings of the agent from environment variables (see ``.env.example``).

Nothing here reads a file. ``uv run --env-file .env autotrace-ai agent ...`` passes the
variables of a local ``.env`` on.
"""

from collections.abc import Mapping
from typing import Final

from pydantic import BaseModel, ConfigDict, Field, SecretStr

from autotrace_ai.schemas.agent import AgentConfig

DEFAULT_BASE_URL: Final = "https://openrouter.ai/api/v1"
SUPPORTED_PROVIDER: Final = "openrouter"


class SettingsError(ValueError):
    """An environment variable is missing or invalid."""


class LlmSettings(BaseModel):
    """How to reach the language model. The key is never printed or stored."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    model: str = Field(min_length=1, max_length=100)
    api_key: SecretStr
    base_url: str = Field(default=DEFAULT_BASE_URL, pattern=r"^https?://\S+$")
    max_output_tokens: int = Field(default=2000, ge=64, le=32_000)
    max_retries: int = Field(default=2, ge=0, le=5)
    max_cost_usd: float = Field(default=0.10, gt=0.0, le=100.0)
    timeout_s: float = Field(default=60.0, gt=0.0, le=600.0)


def _number(environ: Mapping[str, str], name: str, default: str) -> str:
    return environ.get(name, "").strip() or default


def llm_settings(environ: Mapping[str, str], *, model: str | None = None) -> LlmSettings:
    """Return the language model settings.

    Args:
        environ: Environment variables.
        model: Model to use instead of ``LLM_MODEL``.

    Raises:
        SettingsError: If a variable is missing or invalid. The message names it, without
            its value.
    """
    provider = environ.get("LLM_PROVIDER", "").strip().lower() or SUPPORTED_PROVIDER
    if provider != SUPPORTED_PROVIDER:
        raise SettingsError(
            f"LLM_PROVIDER must be {SUPPORTED_PROVIDER}; for another OpenAI-compatible service, "
            "set LLM_BASE_URL"
        )
    name = model or environ.get("LLM_MODEL", "").strip()
    key = environ.get("OPENROUTER_API_KEY", "").strip()
    for variable, value in (("LLM_MODEL", name), ("OPENROUTER_API_KEY", key)):
        if not value:
            raise SettingsError(f"{variable} is not set; see .env.example")
    try:
        return LlmSettings(
            model=name,
            api_key=SecretStr(key),
            base_url=environ.get("LLM_BASE_URL", "").strip() or DEFAULT_BASE_URL,
            max_output_tokens=int(_number(environ, "LLM_MAX_OUTPUT_TOKENS", "2000")),
            max_retries=int(_number(environ, "MAX_LLM_RETRIES", "2")),
            max_cost_usd=float(_number(environ, "MAX_INVESTIGATION_COST_USD", "0.10")),
        )
    except ValueError as exc:
        raise SettingsError(_without_values(exc)) from None


def agent_config(environ: Mapping[str, str], **overrides: int | None) -> AgentConfig:
    """Return the limits of an investigation; an override that is not ``None`` wins.

    Raises:
        SettingsError: If a variable or an override is invalid.
    """
    try:
        values: dict[str, int | bool] = {
            "max_simulations": int(_number(environ, "MAX_INVESTIGATION_RUNS", "20")),
            "max_iterations": int(_number(environ, "MAX_AGENT_ITERATIONS", "10")),
            "fall_back_to_rules": _flag(environ, "ENABLE_DETERMINISTIC_MODE", default=True),
        }
        values.update({name: value for name, value in overrides.items() if value is not None})
        return AgentConfig.model_validate(values)
    except ValueError as exc:
        raise SettingsError(_without_values(exc)) from None


def _flag(environ: Mapping[str, str], name: str, *, default: bool) -> bool:
    text = environ.get(name, "").strip().lower()
    if not text:
        return default
    if text not in ("true", "false", "1", "0", "yes", "no"):
        raise SettingsError(f"{name} must be true or false")
    return text in ("true", "1", "yes")


def _without_values(exc: ValueError) -> str:
    """Describe an invalid setting without repeating its value, which may be a secret."""
    if isinstance(exc, SettingsError):
        return str(exc)
    errors = getattr(exc, "errors", None)
    if errors is None:
        return "a numeric agent setting is not a number; see .env.example"
    return "invalid agent setting: " + "; ".join(
        f"{'.'.join(str(part) for part in e['loc'])}: {e['msg']}" for e in errors()
    )
