"""The memory engine.

Pipeline for `Memory.add(messages, user_id)`:

1. Extract   - an LLM turns the conversation into short facts about the user.
2. Retrieve  - each fact AND the raw user message are embedded and used to pull related
               existing memories. Searching with the raw message too means an old memory
               is found even when the extractor phrases a contradiction oddly.
3. Decide    - a second LLM call compares new facts against those memories and returns
               ADD / UPDATE / DELETE operations. Existing memories get small integer ids,
               so the model never has to copy (or hallucinate) UUIDs.
4. Apply     - operations are validated, written to the vector store and to the audit log.

`strategy="naive"` skips steps 2-3 and just appends every fact. It exists as the baseline
in the eval suite, so the value of the update step is measured, not assumed.
"""

from __future__ import annotations

import json
import logging
from dataclasses import asdict, dataclass
from datetime import date
from typing import Literal

from mnemo import prompts
from mnemo.embeddings import Embedder
from mnemo.history import HistoryLog
from mnemo.llm import LLM, LLMOutputError, parse_json
from mnemo.store import MemoryRecord, QdrantStore

log = logging.getLogger("mnemo")

Messages = list[dict[str, str]]
Strategy = Literal["smart", "naive"]


@dataclass
class MemoryEvent:
    event: str  # ADD | UPDATE | DELETE
    memory_id: str
    text: str | None
    previous_text: str | None = None

    def to_dict(self) -> dict:
        return asdict(self)


def _normalize(text: str) -> str:
    return " ".join(text.lower().strip().rstrip(".").split())


def _format_conversation(messages: Messages) -> str:
    return "\n".join(f"{m['role'].capitalize()}: {m['content']}" for m in messages)


class Memory:
    def __init__(
        self,
        llm: LLM,
        embedder: Embedder,
        store: QdrantStore,
        history: HistoryLog | None = None,
        *,
        strategy: Strategy = "smart",
        candidates_per_query: int = 5,
    ):
        self.llm = llm
        self.embedder = embedder
        self.store = store
        self.history = history or HistoryLog(":memory:")
        self.strategy = strategy
        self.candidates_per_query = candidates_per_query

    @classmethod
    def from_settings(cls, settings=None, **kwargs) -> "Memory":
        from mnemo.config import Settings
        from mnemo.embeddings import FastEmbedEmbedder
        from mnemo.llm import OpenAICompatibleLLM

        s = settings or Settings.from_env()
        llm = OpenAICompatibleLLM(s.llm_base_url, s.llm_api_key, s.llm_model)  # fails fast w/o key
        embedder = FastEmbedEmbedder(s.embed_model)
        store = QdrantStore(
            embedder.dim,
            s.collection,
            url=s.qdrant_url,
            api_key=s.qdrant_api_key,
            path=s.qdrant_path,
        )
        return cls(llm, embedder, store, HistoryLog(s.history_db), **kwargs)

    # -- public API --------------------------------------------------------------
    def add(self, messages: str | Messages, user_id: str) -> list[MemoryEvent]:
        """Learn from a message or conversation. Returns the changes made to memory."""
        if isinstance(messages, str):
            messages = [{"role": "user", "content": messages}]

        facts = self.extract_facts(messages)
        if not facts:
            return []
        if self.strategy == "naive":
            return [e for e in (self._add(f, user_id) for f in facts) if e]

        candidates = self._related_memories(facts, messages, user_id)
        actions = self.decide(facts, candidates)
        return self._apply(actions, candidates, user_id)

    def search(self, query: str, user_id: str, limit: int = 5) -> list[MemoryRecord]:
        [vector] = self.embedder.embed([query])
        return self.store.search(vector, user_id, limit)

    def get_all(self, user_id: str) -> list[MemoryRecord]:
        return self.store.list(user_id)

    def delete(self, memory_id: str) -> bool:
        record = self.store.get(memory_id)
        if record is None:
            return False
        self.store.delete(memory_id)
        self.history.record(memory_id, record.user_id, "DELETE", record.text, None)
        return True

    def reset(self, user_id: str) -> None:
        for record in self.store.list(user_id):
            self.delete(record.id)

    def close(self) -> None:
        """Release the vector store (the embedded on-disk store holds a file lock)."""
        self.store.client.close()

    # -- pipeline steps ----------------------------------------------------------
    def extract_facts(self, messages: Messages) -> list[str]:
        system = prompts.FACT_EXTRACTION.replace("<<today>>", date.today().isoformat())
        data = self._ask_json(
            [
                {"role": "system", "content": system},
                {"role": "user", "content": "Conversation:\n" + _format_conversation(messages)},
            ]
        )
        facts = data.get("facts", [])
        if not isinstance(facts, list):
            return []
        return [f.strip() for f in facts if isinstance(f, str) and f.strip()]

    def decide(self, facts: list[str], candidates: list[MemoryRecord]) -> list[dict]:
        existing = [{"id": i, "text": rec.text} for i, rec in enumerate(candidates)]
        data = self._ask_json(
            [
                {"role": "system", "content": prompts.MEMORY_UPDATE},
                {
                    "role": "user",
                    "content": f"EXISTING memories:\n{json.dumps(existing)}\n\n"
                    f"NEW facts:\n{json.dumps(facts)}",
                },
            ]
        )
        actions = data.get("actions", [])
        return [a for a in actions if isinstance(a, dict)] if isinstance(actions, list) else []

    def _related_memories(
        self, facts: list[str], messages: Messages, user_id: str
    ) -> list[MemoryRecord]:
        queries = list(facts)
        user_text = " ".join(m["content"] for m in messages if m["role"] == "user").strip()
        if user_text:
            queries.append(user_text)
        found: dict[str, MemoryRecord] = {}
        for vector in self.embedder.embed(queries):
            for record in self.store.search(vector, user_id, self.candidates_per_query):
                found.setdefault(record.id, record)
        return list(found.values())

    def _apply(
        self, actions: list[dict], candidates: list[MemoryRecord], user_id: str
    ) -> list[MemoryEvent]:
        events: list[MemoryEvent] = []
        touched: set[int] = set()
        known = {_normalize(c.text) for c in candidates}

        for action in actions:
            event = str(action.get("event", "")).upper()
            text = (action.get("text") or "").strip()
            idx = action.get("id")
            if isinstance(idx, str) and idx.isdigit():
                idx = int(idx)

            if event == "ADD":
                if not text or _normalize(text) in known:
                    continue
                if (e := self._add(text, user_id)) is not None:
                    known.add(_normalize(text))
                    events.append(e)
                continue

            if event not in ("UPDATE", "DELETE"):
                continue  # NONE / unknown
            if not isinstance(idx, int) or not 0 <= idx < len(candidates) or idx in touched:
                log.warning("Ignoring %s with invalid or repeated id %r", event, idx)
                continue
            target = candidates[idx]
            touched.add(idx)

            if event == "DELETE":
                self.store.delete(target.id)
                self.history.record(target.id, user_id, "DELETE", target.text, None)
                events.append(MemoryEvent("DELETE", target.id, None, target.text))
            elif text and _normalize(text) != _normalize(target.text):
                [vector] = self.embedder.embed([text])
                self.store.update(target.id, text, vector)
                self.history.record(target.id, user_id, "UPDATE", target.text, text)
                known.add(_normalize(text))
                events.append(MemoryEvent("UPDATE", target.id, text, target.text))
        return events

    def _add(self, text: str, user_id: str) -> MemoryEvent | None:
        [vector] = self.embedder.embed([text])
        record = self.store.insert(text, vector, user_id)
        self.history.record(record.id, user_id, "ADD", None, text)
        return MemoryEvent("ADD", record.id, text)

    def _ask_json(self, messages: Messages, retries: int = 1) -> dict:
        for attempt in range(retries + 1):
            raw = self.llm.complete(messages, json_mode=True)
            try:
                return parse_json(raw)
            except LLMOutputError:
                if attempt == retries:
                    raise
                log.warning("Model returned invalid JSON, retrying")
        return {}
