"""Thin LLM abstraction. Anything with a `complete()` method works (handy for tests)."""

from __future__ import annotations

import json
import logging
import os
import re
import threading
from dataclasses import dataclass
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

    def __init__(self, base_url: str, api_key: str | None, model: str, max_retries: int = 5,
                 strict_json: bool = True):
        # strict_json=False: never send response_format (routers like FreeLLMAPI can't honor it on most
        # free models). The prompts already ask for JSON and parse_json tolerates loose output.
        self.strict_json = strict_json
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
        json_mode = json_mode and self.strict_json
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


# --- free providers and fallback chains ---------------------------------------------------------

logger = logging.getLogger("mnemo.llm")


@dataclass(frozen=True)
class Preset:
    """A free provider that speaks the OpenAI chat-completions API."""

    base_url: str
    key_envs: tuple[str, ...]
    model: str
    url_env: str | None = None   # overrides base_url
    model_env: str | None = None  # overrides model
    signup: str = ""
    strict_json: bool = True      # False: don't send response_format (unsupported by most routed models)


PRESETS: dict[str, Preset] = {
    # Local router pooling hundreds of free models (https://github.com/tashfeenahmed/freellmapi).
    # The desktop app's port is read from its config file; the server install uses :3001.
    "freellmapi": Preset("http://localhost:3001/v1", ("FREELLMAPI_KEY",), "auto",
                         "FREELLMAPI_URL", "MNEMO_FREELLMAPI_MODEL",
                         "copy the key from the FreeLLMAPI dashboard ('Copy API key')", strict_json=False),
    # Local router over the providers you connect (https://github.com/cheaper-inference/OmniRoute).
    "omniroute": Preset("http://127.0.0.1:20128/v1", ("OMNIROUTE_API_KEY",), "auto/best-chat",
                        "OMNIROUTE_URL", "MNEMO_OMNIROUTE_MODEL",
                        "create one in the OmniRoute dashboard under Endpoints"),
    "groq": Preset("https://api.groq.com/openai/v1", ("GROQ_API_KEY",), "openai/gpt-oss-20b",
                   None, "MNEMO_GROQ_MODEL", "https://console.groq.com/keys"),
    "gemini": Preset("https://generativelanguage.googleapis.com/v1beta/openai/",
                     ("GEMINI_API_KEY", "GOOGLE_API_KEY"), "gemini-flash-latest",
                     None, "MNEMO_GEMINI_MODEL", "https://aistudio.google.com/apikey"),
}


def _freellmapi_desktop_port() -> int | None:
    """The FreeLLMAPI desktop app keeps its port in config.json (31415 by default)."""
    for path in (
        os.path.join(os.environ.get("APPDATA", ""), "FreeLLMAPI", "config.json"),
        os.path.expanduser("~/Library/Application Support/FreeLLMAPI/config.json"),
        os.path.expanduser("~/.config/FreeLLMAPI/config.json"),
    ):
        try:
            with open(path, encoding="utf-8") as fh:
                port = json.load(fh).get("port")
        except (OSError, ValueError, AttributeError):
            continue
        if isinstance(port, int):
            return port
    return None


def preset_settings(name: str) -> tuple[str, str | None, str]:
    """(base_url, api_key or None, model) for a preset, read from the environment."""
    if name not in PRESETS:
        raise ConfigError(f"Unknown provider {name!r} in MNEMO_LLM_FALLBACKS. Choose from: {', '.join(PRESETS)}")
    p = PRESETS[name]
    url = (os.getenv(p.url_env) if p.url_env else None) or None
    if url is None and name == "freellmapi":
        port = _freellmapi_desktop_port()
        url = f"http://127.0.0.1:{port}/v1" if port else None
    key = next((os.getenv(k) for k in p.key_envs if os.getenv(k)), None)
    model = (os.getenv(p.model_env) if p.model_env else None) or p.model
    return url or p.base_url, key, model


# Errors that mean "this provider can't answer right now" - try the next one.
# A 400/422 means the request itself is wrong, so another provider wouldn't help.
_NON_FALLBACK_STATUS = {400, 422}


def is_provider_failure(exc: BaseException) -> bool:
    try:
        import openai
    except ImportError:  # pragma: no cover
        return False
    if isinstance(exc, openai.APIConnectionError):  # includes timeouts
        return True
    if isinstance(exc, openai.APIStatusError):
        return exc.status_code not in _NON_FALLBACK_STATUS
    return False


class FallbackLLM:
    """Several LLMs in order. When one fails with a provider error (busy, rate-limited, down,
    out of quota, model retired), the next answers, and the chain stays on the one that
    worked for later calls. Request errors (bad input) are raised immediately."""

    def __init__(self, members: list[tuple[str, Any]]):
        if not members:
            raise ConfigError("FallbackLLM needs at least one LLM")
        self.members = members
        self._active = 0
        self._lock = threading.Lock()

    @property
    def name(self) -> str:
        label, llm = self.members[self._active]
        return f"{label}:{getattr(llm, 'model', '?')}"

    @property
    def model(self) -> str:
        return getattr(self.members[self._active][1], "model", "?")

    def describe(self) -> str:
        return " -> ".join(f"{label}:{getattr(llm, 'model', '?')}" for label, llm in self.members)

    def take_tokens(self) -> int:
        return sum(take_tokens(llm) for _, llm in self.members)

    def complete(self, messages: list[dict[str, str]], *, json_mode: bool = False,
                 temperature: float = 0.0) -> str:
        start = self._active
        for i in range(start, len(self.members)):
            label, llm = self.members[i]
            try:
                reply = llm.complete(messages, json_mode=json_mode, temperature=temperature)
            except Exception as exc:
                if i == len(self.members) - 1 or not is_provider_failure(exc):
                    raise
                nxt = self.members[i + 1][0]
                logger.warning("%s failed (%s: %s); switching to %s",
                               label, exc.__class__.__name__, str(exc).splitlines()[0][:150], nxt)
                continue
            if i != start:
                with self._lock:
                    self._active = max(self._active, i)  # only ever step down the chain
            return reply
        raise AssertionError("unreachable")


def build_llm(settings: Any, model: str | None = None, max_retries: int = 5) -> Any:
    """The configured LLM: the MNEMO_LLM_* endpoint, then each MNEMO_LLM_FALLBACKS provider.

    `model` overrides the primary endpoint's model (e.g. the chat model); fallback providers
    use their own model. Raises ConfigError when nothing usable is configured.
    """
    members: list[tuple[str, Any]] = []
    fallbacks = tuple(getattr(settings, "llm_fallbacks", ()) or ())
    if settings.llm_api_key:
        # With fallbacks available, don't spend minutes retrying a rate-limited primary.
        retries = 2 if fallbacks else max_retries
        members.append(("primary", OpenAICompatibleLLM(settings.llm_base_url, settings.llm_api_key,
                                                       model or settings.llm_model, max_retries=retries)))
    missing = []
    for i, name in enumerate(fallbacks):
        url, key, preset_model = preset_settings(name)
        if not key:
            missing.append(f"{name} ({' or '.join(PRESETS[name].key_envs)}: {PRESETS[name].signup})")
            continue
        last = i == len(fallbacks) - 1
        members.append((name, OpenAICompatibleLLM(url, key, preset_model, max_retries=max_retries if last else 2,
                                                  strict_json=PRESETS[name].strict_json)))
    for m in missing:
        logger.warning("skipping fallback provider %s: key not set", m)
    if not members:
        hint = f" Missing keys: {'; '.join(missing)}." if missing else ""
        raise ConfigError(
            "No LLM configured. Set MNEMO_LLM_API_KEY (free key: https://console.groq.com/keys) "
            "and/or MNEMO_LLM_FALLBACKS (e.g. freellmapi,omniroute) in your .env file." + hint
        )
    return members[0][1] if len(members) == 1 else FallbackLLM(members)


def describe_llm(llm: Any) -> str:
    """Human-readable model / chain description for UIs."""
    describe = getattr(llm, "describe", None)
    return describe() if callable(describe) else str(getattr(llm, "model", "?"))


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
