"""Thin LLM abstraction. Anything with a `complete()` method works (handy for tests)."""

from __future__ import annotations

import json
import re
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

    def complete(
        self,
        messages: list[dict[str, str]],
        *,
        json_mode: bool = False,
        temperature: float = 0.0,
    ) -> str:
        kwargs: dict[str, Any] = {}
        if json_mode:
            kwargs["response_format"] = {"type": "json_object"}
        response = self._client.chat.completions.create(
            model=self.model,
            messages=messages,  # type: ignore[arg-type]
            temperature=temperature,
            **kwargs,
        )
        return response.choices[0].message.content or ""


_FENCE = re.compile(r"^```(?:json)?\s*|\s*```$", re.IGNORECASE)


def parse_json(text: str) -> dict[str, Any]:
    """Parse a JSON object from model output, tolerating code fences and surrounding prose."""
    cleaned = _FENCE.sub("", text.strip())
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
