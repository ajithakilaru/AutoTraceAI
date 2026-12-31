"""The language model behind one narrow method: messages in, a validated object out."""

from typing import Any, Protocol, TypeVar

import openai
from langchain_core.exceptions import OutputParserException
from langchain_core.messages import AIMessage
from langchain_openai import ChatOpenAI
from pydantic import BaseModel, ValidationError

from autotrace_ai.agents.settings import LlmSettings
from autotrace_ai.schemas.agent import ModelUsage

T = TypeVar("T", bound=BaseModel)


class ProviderError(Exception):
    """The language model gave no usable answer. The message is safe to show and store."""


class StructuredModel(Protocol):
    """A language model that answers with an instance of a schema."""

    def complete(self, system: str, user: str, schema: type[T]) -> T:
        """Return the answer to ``user``, validated as ``schema``.

        Raises:
            ProviderError: If there is no valid answer.
        """
        ...

    @property
    def usage(self) -> ModelUsage:
        """Requests, tokens and cost so far."""
        ...


class OpenRouterModel:
    """An OpenRouter model, or any service with the same (OpenAI chat) interface.

    An answer that does not fit the schema is asked for again, with the reason, at most
    ``max_retries`` times. No request is sent once the reported cost reaches the limit; a
    single answer can still go a little beyond it.
    """

    def __init__(self, settings: LlmSettings) -> None:
        self._settings = settings
        self._chat = ChatOpenAI(
            model=settings.model,
            api_key=settings.api_key,
            base_url=settings.base_url,
            temperature=0.0,
            max_tokens=settings.max_output_tokens,
            max_retries=settings.max_retries,  # connection errors, rate limits, server errors
            timeout=settings.timeout_s,
            use_responses_api=False,
        )
        self._calls = self._input = self._output = 0
        self._cost: float | None = None

    @property
    def usage(self) -> ModelUsage:
        """Requests, tokens and cost so far."""
        return ModelUsage(
            model=self._settings.model,
            calls=self._calls,
            input_tokens=self._input,
            output_tokens=self._output,
            cost_usd=self._cost,
        )

    def complete(self, system: str, user: str, schema: type[T]) -> T:
        """Return the validated answer.

        Raises:
            ProviderError: If the service fails, the cost limit is reached, or no answer fits.
        """
        structured = self._chat.with_structured_output(
            schema, method="function_calling", include_raw=True
        )
        messages = [("system", system), ("user", user)]
        problem = "no answer"
        for _ in range(self._settings.max_retries + 1):
            if self._cost is not None and self._cost >= self._settings.max_cost_usd:
                raise ProviderError("the cost limit of the investigation is reached")
            self._calls += 1
            try:
                answer = structured.invoke(messages)
            except openai.APIStatusError as exc:
                raise ProviderError(f"the provider answered with HTTP {exc.status_code}") from None
            except openai.OpenAIError as exc:
                raise ProviderError(f"the provider failed ({type(exc).__name__})") from None
            except (OutputParserException, ValueError, KeyError, TypeError) as exc:
                raise ProviderError(f"unreadable answer ({type(exc).__name__})") from None
            assert isinstance(answer, dict)  # because of include_raw
            self._count(answer.get("raw"))
            parsed = answer.get("parsed")
            if isinstance(parsed, schema):
                return parsed
            problem = _describe(answer.get("parsing_error"))
            messages = [
                ("system", system),
                ("user", f"{user}\n\nYour last answer was not valid: {problem}. Answer again."),
            ]
        raise ProviderError(f"no valid answer after {self._settings.max_retries + 1} attempts")

    def _count(self, raw: Any) -> None:
        if not isinstance(raw, AIMessage):
            return
        if raw.usage_metadata is not None:
            self._input += raw.usage_metadata["input_tokens"]
            self._output += raw.usage_metadata["output_tokens"]
        cost = (raw.response_metadata.get("token_usage") or {}).get("cost")
        if isinstance(cost, (int, float)) and cost >= 0:
            self._cost = (self._cost or 0.0) + float(cost)


def _describe(error: Any) -> str:
    if isinstance(error, ValidationError):
        return "; ".join(
            f"{'.'.join(str(part) for part in e['loc'])}: {e['msg']}" for e in error.errors()[:5]
        )
    return "it did not call the function"
