"""Fallback chains across free providers (FreeLLMAPI, OmniRoute, Groq, Gemini). Offline."""

from __future__ import annotations

import json

import httpx
import openai
import pytest

from mnemo.config import Settings
from mnemo.llm import (
    ConfigError,
    FallbackLLM,
    OpenAICompatibleLLM,
    build_llm,
    describe_llm,
    is_provider_failure,
    preset_settings,
)

ROUTER_ENV = ("FREELLMAPI_KEY", "FREELLMAPI_URL", "OMNIROUTE_API_KEY", "OMNIROUTE_URL", "GROQ_API_KEY",
              "GEMINI_API_KEY", "GOOGLE_API_KEY", "MNEMO_LLM_API_KEY", "MNEMO_LLM_FALLBACKS",
              "MNEMO_OMNIROUTE_MODEL", "MNEMO_FREELLMAPI_MODEL")


@pytest.fixture(autouse=True)
def clean_env(monkeypatch, tmp_path):
    for name in ROUTER_ENV:
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setenv("APPDATA", str(tmp_path))  # no FreeLLMAPI desktop config


def status_error(code: int) -> openai.APIStatusError:
    request = httpx.Request("POST", "http://test/v1/chat/completions")
    response = httpx.Response(code, request=request, json={"error": {"message": "nope"}})
    cls = {429: openai.RateLimitError, 400: openai.BadRequestError,
           401: openai.AuthenticationError, 503: openai.InternalServerError}.get(code, openai.APIStatusError)
    return cls("nope", response=response, body=None)


class Fake:
    def __init__(self, model, outcome):
        self.model, self.outcome, self.calls, self.tokens = model, outcome, 0, 0

    def complete(self, messages, *, json_mode=False, temperature=0.0):
        self.calls += 1
        if isinstance(self.outcome, BaseException):
            raise self.outcome
        self.tokens += 10
        return self.outcome

    def take_tokens(self):
        used, self.tokens = self.tokens, 0
        return used


def test_provider_failures_vs_request_errors():
    assert is_provider_failure(status_error(429))
    assert is_provider_failure(status_error(503))
    assert is_provider_failure(status_error(401))   # bad/expired key: another provider may work
    assert is_provider_failure(openai.APIConnectionError(request=httpx.Request("POST", "http://x")))
    assert not is_provider_failure(status_error(400))  # our request is wrong everywhere
    assert not is_provider_failure(ValueError("x"))


def test_chain_falls_through_and_sticks():
    groq = Fake("gpt-oss", status_error(429))
    free = Fake("auto", '{"facts": []}')
    omni = Fake("auto/best-chat", "unused")
    chain = FallbackLLM([("primary", groq), ("freellmapi", free), ("omniroute", omni)])
    assert chain.complete([{"role": "user", "content": "hi"}]) == '{"facts": []}'
    assert chain.name == "freellmapi:auto"
    chain.complete([{"role": "user", "content": "again"}])
    assert (groq.calls, free.calls, omni.calls) == (1, 2, 0)  # stayed on the provider that worked
    assert chain.take_tokens() == 20
    assert describe_llm(chain) == "primary:gpt-oss -> freellmapi:auto -> omniroute:auto/best-chat"


def test_request_error_is_not_hidden_by_fallback():
    chain = FallbackLLM([("primary", Fake("a", status_error(400))), ("freellmapi", Fake("auto", "ok"))])
    with pytest.raises(openai.BadRequestError):
        chain.complete([])


def test_last_provider_error_is_raised():
    chain = FallbackLLM([("a", Fake("a", status_error(503))), ("b", Fake("b", status_error(429)))])
    with pytest.raises(openai.RateLimitError):
        chain.complete([])


def test_presets_read_env_and_desktop_port(monkeypatch, tmp_path):
    (tmp_path / "FreeLLMAPI").mkdir()
    (tmp_path / "FreeLLMAPI" / "config.json").write_text(json.dumps({"port": 31415}))
    monkeypatch.setenv("FREELLMAPI_KEY", "freellmapi-x")
    assert preset_settings("freellmapi") == ("http://127.0.0.1:31415/v1", "freellmapi-x", "auto")
    monkeypatch.setenv("FREELLMAPI_URL", "http://elsewhere:9/v1")
    assert preset_settings("freellmapi")[0] == "http://elsewhere:9/v1"
    monkeypatch.setenv("OMNIROUTE_API_KEY", "o")
    monkeypatch.setenv("MNEMO_OMNIROUTE_MODEL", "auto/best-coding")
    assert preset_settings("omniroute") == ("http://127.0.0.1:20128/v1", "o", "auto/best-coding")
    with pytest.raises(ConfigError, match="Unknown provider"):
        preset_settings("nope")


def test_build_llm_shapes(monkeypatch):
    # nothing configured: a clear error that mentions both options
    with pytest.raises(ConfigError, match="MNEMO_LLM_FALLBACKS"):
        build_llm(Settings.from_env())
    # primary only: the plain client, exactly as before
    monkeypatch.setenv("MNEMO_LLM_API_KEY", "gsk")
    assert isinstance(build_llm(Settings.from_env()), OpenAICompatibleLLM)
    # primary + routers; a router without a key is skipped
    monkeypatch.setenv("MNEMO_LLM_FALLBACKS", "freellmapi, omniroute")
    monkeypatch.setenv("OMNIROUTE_API_KEY", "o")
    chain = build_llm(Settings.from_env(), model="chat-model")
    assert isinstance(chain, FallbackLLM)
    assert [label for label, _ in chain.members] == ["primary", "omniroute"]
    assert chain.members[0][1].model == "chat-model"
    # routers only (no primary key)
    monkeypatch.delenv("MNEMO_LLM_API_KEY")
    monkeypatch.setenv("FREELLMAPI_KEY", "f")
    chain = build_llm(Settings.from_env())
    assert [label for label, _ in chain.members] == ["freellmapi", "omniroute"]
    # FreeLLMAPI's free models mostly can't honor response_format, so it is never sent there
    assert chain.members[0][1].strict_json is False
    assert chain.members[1][1].strict_json is True


def test_strict_json_off_drops_response_format():
    sent = {}

    class Completions:
        def create(self, **kwargs):
            sent.update(kwargs)
            msg = type("M", (), {"content": "{}"})()
            return type("R", (), {"usage": None, "choices": [type("C", (), {"message": msg})()]})()

    llm = OpenAICompatibleLLM("http://x/v1", "k", "auto", strict_json=False)
    llm._client = type("Client", (), {"chat": type("Chat", (), {"completions": Completions()})()})()
    llm.complete([{"role": "user", "content": "hi"}], json_mode=True)
    assert "response_format" not in sent
