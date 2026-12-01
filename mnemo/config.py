"""Configuration, read from environment variables (or a .env file)."""

from __future__ import annotations

import os
from dataclasses import dataclass

from dotenv import load_dotenv

load_dotenv()


def _env(name: str, default: str | None = None) -> str | None:
    value = os.getenv(name)
    return value if value not in (None, "") else default


@dataclass(frozen=True)
class Settings:
    # Any OpenAI-compatible chat endpoint. Defaults to Groq's free tier.
    llm_base_url: str = "https://api.groq.com/openai/v1"
    llm_api_key: str | None = None
    # Model used for memory operations (fact extraction + update decisions). gpt-oss-20b scored within
    # one scenario of 120b on the eval suite at ~3.5x lower latency (see README, Evaluation).
    llm_model: str = "openai/gpt-oss-20b"
    # Model used to talk to the user. Defaults to llm_model.
    chat_model: str | None = None
    # Free providers tried in order when the endpoint above fails (busy, rate-limited, down, out of
    # quota): any of "freellmapi", "omniroute", "groq", "gemini". With no MNEMO_LLM_API_KEY, they
    # are the whole chain. See mnemo/llm.py PRESETS.
    llm_fallbacks: tuple[str, ...] = ()

    # Local embedding model (runs on CPU via fastembed, no API key needed).
    embed_model: str = "BAAI/bge-small-en-v1.5"

    # Vector store: Qdrant server if qdrant_url is set, otherwise embedded on disk.
    qdrant_url: str | None = None
    qdrant_api_key: str | None = None
    qdrant_path: str = "./data/qdrant"
    collection: str = "mnemo_memories"

    # SQLite audit log of every ADD / UPDATE / DELETE.
    history_db: str = "./data/history.sqlite"

    search_limit: int = 5
    # Recalled memories scoring below this cosine similarity are dropped. 0.50 maximised
    # recall-weighted F2 on evals/recall_benchmark.json (see evals/run_recall.py).
    recall_min_score: float = 0.50

    # Public demo mode (web app): every visitor gets a private, random memory space,
    # the user switcher is hidden, and messages per visitor session are capped.
    public_demo: bool = False
    demo_message_limit: int = 25

    @classmethod
    def from_env(cls) -> "Settings":
        defaults = cls()
        return cls(
            llm_base_url=_env("MNEMO_LLM_BASE_URL", defaults.llm_base_url),
            llm_api_key=_env("MNEMO_LLM_API_KEY"),
            llm_model=_env("MNEMO_LLM_MODEL", defaults.llm_model),
            chat_model=_env("MNEMO_CHAT_MODEL"),
            llm_fallbacks=tuple(
                name.strip().lower() for name in (_env("MNEMO_LLM_FALLBACKS", "") or "").split(",") if name.strip()
            ),
            embed_model=_env("MNEMO_EMBED_MODEL", defaults.embed_model),
            qdrant_url=_env("MNEMO_QDRANT_URL"),
            qdrant_api_key=_env("MNEMO_QDRANT_API_KEY"),
            qdrant_path=_env("MNEMO_QDRANT_PATH", defaults.qdrant_path),
            collection=_env("MNEMO_COLLECTION", defaults.collection),
            history_db=_env("MNEMO_HISTORY_DB", defaults.history_db),
            search_limit=int(_env("MNEMO_SEARCH_LIMIT", str(defaults.search_limit))),
            recall_min_score=float(_env("MNEMO_RECALL_MIN_SCORE", str(defaults.recall_min_score))),
            public_demo=(_env("MNEMO_PUBLIC_DEMO", "") or "").lower() in ("1", "true", "yes"),
            demo_message_limit=int(_env("MNEMO_DEMO_MESSAGE_LIMIT", str(defaults.demo_message_limit))),
        )

    @property
    def effective_chat_model(self) -> str:
        return self.chat_model or self.llm_model
