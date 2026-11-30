"""Thin LLM abstraction. Anything with a `complete()` method works (handy for tests)."""

from __future__ import annotations

import json
import re
import threading
from typing import Any, Protocol


class ConfigError(RuntimeError):
    pass


class LLMOutputError(ValueError):
    pass


class LLM(Protocol):
    def complete(
        self,
        messages: list[dict[str, str]],
        *,
        json_mode: bool = False,
        temperature: float = 0.0,
    ) -> str: ...


class OpenAICompatibleLLM:
    """Works with Groq, OpenAI, Gemini (OpenAI endpoint), OpenRouter, Ollama, LM Studio..."""

    def __init__(self, base_url: str, api_key: str | None, model: str, max_retries: int = 5):
        if not api_key:
            raise ConfigError(
                "MNEMO_LLM_API_KEY is not set. Get a free key at https://console.groq.com/keys "
                "and put it in your .env file (for a local Ollama server any value works, e.g. 'ollama')."
            )
        from openai import OpenAI

        self._client = OpenAI(base_url=base_url, api_key=api_key, max_retries=max_retries)
        self.model = model
        # Token usage is counted per thread: Streamlit serves each visitor on its own thread,
        # so a shared client must not mix one visitor's usage into another's metrics.
        self._usage = threading.local()

    def take_tokens(self) -> int:
        """Return tokens used by this thread since the last call, and reset the counter."""
        used = getattr(self._usage, "tokens", 0)
        self._usage.tokens = 0
        return used

    def complete(
        self,
        messages: list[dict[str, str]],
        *,
        json_mode: bool = False,
        temperature: float = 0.0,
    ) -> str:
        from openai import BadRequestError

        kwargs: dict[str, Any] = {}
        if json_mode:
            kwargs["response_format"] = {"type": "json_object"}
        try:
            response = self._client.chat.completions.create(
                model=self.model,
                messages=messages,  # type: ignore[arg-type]
                temperature=temperature,
                **kwargs,
            )
        except BadRequestError as exc:
            # Some providers (Groq) reject the request outright when the model's output fails
            # their JSON validation. Retry once without strict mode; parse_json is tolerant.
            if not json_mode or "json" not in str(exc).lower():
                raise
            response = self._client.chat.completions.create(
                model=self.model,
                messages=messages,  # type: ignore[arg-type]
                temperature=temperature,
            )
        if response.usage is not None:
            self._usage.tokens = getattr(self._usage, "tokens", 0) + (response.usage.total_tokens or 0)
        return response.choices[0].message.content or ""


def take_tokens(llm: Any) -> int:
    """Tokens used by `llm` on this thread since last asked; 0 for LLMs that don't track usage."""
    taker = getattr(llm, "take_tokens", None)
    return taker() if callable(taker) else 0


_FENCE = re.compile(r"^```(?:json)?\s*|\s*```$", re.IGNORECASE)
_THINK = re.compile(r"<think>.*?</think>", re.DOTALL | re.IGNORECASE)


def parse_json(text: str) -> dict[str, Any]:
    """Parse a JSON object from model output, tolerating code fences, reasoning blocks and prose."""
    cleaned = _FENCE.sub("", _THINK.sub("", text).strip())
    try:
        value = json.loads(cleaned)
    except json.JSONDecodeError:
        start, end = cleaned.find("{"), cleaned.rfind("}")
        if start == -1 or end <= start:
            raise LLMOutputError(f"No JSON object in model output: {text[:200]!r}") from None
        try:
            value = json.loads(cleaned[start : end + 1])
        except json.JSONDecodeError as exc:
            raise LLMOutputError(f"Invalid JSON in model output: {text[:200]!r}") from exc
    if not isinstance(value, dict):
        raise LLMOutputError(f"Expected a JSON object, got {type(value).__name__}")
    return value
