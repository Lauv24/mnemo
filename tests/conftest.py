"""Offline test doubles: no network, no model downloads."""

from __future__ import annotations

import hashlib
import json
import math
import re

import pytest

from mnemo.history import HistoryLog
from mnemo.memory import Memory
from mnemo.store import QdrantStore


class HashEmbedder:
    """Deterministic bag-of-words embedding: texts sharing words are similar."""

    dim = 128

    def embed(self, texts):
        out = []
        for text in texts:
            vec = [0.0] * self.dim
            vec[0] = 0.1  # never a zero vector
            for word in re.findall(r"[a-z]+", text.lower()):
                vec[1 + int(hashlib.md5(word.encode()).hexdigest(), 16) % (self.dim - 1)] += 1.0
            norm = math.sqrt(sum(v * v for v in vec))
            out.append([v / norm for v in vec])
        return out


class ScriptedLLM:
    """Replies with queued responses (dicts are JSON-encoded) and records every call."""

    def __init__(self, *responses):
        self.responses = list(responses)
        self.calls: list[list[dict]] = []

    def queue(self, *responses):
        self.responses.extend(responses)

    def complete(self, messages, *, json_mode=False, temperature=0.0):
        self.calls.append(messages)
        if not self.responses:
            raise AssertionError("ScriptedLLM ran out of responses")
        r = self.responses.pop(0)
        return json.dumps(r) if isinstance(r, dict) else r


@pytest.fixture
def llm():
    return ScriptedLLM()


@pytest.fixture
def memory(llm):
    embedder = HashEmbedder()
    store = QdrantStore(embedder.dim, "test", path=":memory:")
    return Memory(llm, embedder, store, HistoryLog(":memory:"))
