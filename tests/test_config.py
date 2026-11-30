from mnemo.config import Settings


def test_public_demo_defaults_off(monkeypatch):
    monkeypatch.delenv("MNEMO_PUBLIC_DEMO", raising=False)
    s = Settings.from_env()
    assert s.public_demo is False
    assert s.demo_message_limit == 25


def test_public_demo_from_env(monkeypatch):
    monkeypatch.setenv("MNEMO_PUBLIC_DEMO", "true")
    monkeypatch.setenv("MNEMO_DEMO_MESSAGE_LIMIT", "5")
    s = Settings.from_env()
    assert s.public_demo is True
    assert s.demo_message_limit == 5


def test_chat_model_falls_back_to_llm_model(monkeypatch):
    monkeypatch.setenv("MNEMO_LLM_MODEL", "some/model")
    monkeypatch.delenv("MNEMO_CHAT_MODEL", raising=False)
    assert Settings.from_env().effective_chat_model == "some/model"
