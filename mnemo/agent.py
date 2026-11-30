"""A chat agent that recalls memories before replying and learns after replying."""

from __future__ import annotations

import time
from dataclasses import dataclass, field

from mnemo import prompts
from mnemo.llm import LLM, take_tokens
from mnemo.memory import Memory, MemoryEvent
from mnemo.metrics import TurnMetrics
from mnemo.store import MemoryRecord


@dataclass
class ChatTurn:
    reply: str
    recalled: list[MemoryRecord] = field(default_factory=list)
    events: list[MemoryEvent] = field(default_factory=list)
    metrics: TurnMetrics | None = None


def _ms_since(start: float) -> float:
    return (time.perf_counter() - start) * 1000


class ChatAgent:
    def __init__(
        self,
        memory: Memory,
        llm: LLM,
        user_id: str,
        *,
        recall_limit: int = 5,
        min_score: float | None = None,
        history_window: int = 20,
    ):
        self.memory = memory
        self.llm = llm
        self.user_id = user_id
        self.recall_limit = recall_limit
        self.min_score = min_score
        self.history_window = history_window
        self.messages: list[dict[str, str]] = []

    def system_prompt(self, recalled: list[MemoryRecord]) -> str:
        lines = "\n".join(
            f"- {r.text} (noted {r.updated_at[:10]})" if r.updated_at else f"- {r.text}"
            for r in recalled
        ) or "(nothing relevant)"
        return prompts.CHAT_SYSTEM.replace("<<memories>>", lines)

    def chat(self, user_message: str, *, learn: bool = True) -> ChatTurn:
        m = TurnMetrics(user_id=self.user_id)
        take_tokens(self.llm), take_tokens(self.memory.llm)  # start this turn's count at zero

        t = time.perf_counter()
        recalled = self.memory.search(
            user_message, self.user_id, self.recall_limit, min_score=self.min_score
        )
        m.recall_ms = _ms_since(t)
        scores = [r.score for r in recalled if r.score is not None]
        m.recalled = len(recalled)
        m.top_score = max(scores) if scores else None
        m.mean_score = sum(scores) / len(scores) if scores else None

        user = {"role": "user", "content": user_message}
        t = time.perf_counter()
        reply = self.llm.complete(
            [{"role": "system", "content": self.system_prompt(recalled)}]
            + self.messages[-self.history_window :]
            + [user],
            temperature=0.7,
        )
        m.reply_ms = _ms_since(t)
        assistant = {"role": "assistant", "content": reply}
        self.messages += [user, assistant]

        events: list[MemoryEvent] = []
        if learn:
            stats: dict = {}
            events = self.memory.add([user, assistant], self.user_id, stats=stats)
            m.extract_ms = stats.get("extract_ms", 0.0)
            m.decide_ms = stats.get("decide_ms", 0.0)
            m.facts = stats.get("facts", 0)
        m.adds = sum(e.event == "ADD" for e in events)
        m.updates = sum(e.event == "UPDATE" for e in events)
        m.deletes = sum(e.event == "DELETE" for e in events)
        m.tokens = take_tokens(self.llm) + (
            take_tokens(self.memory.llm) if self.memory.llm is not self.llm else 0
        )
        self.memory.metrics.record(m)
        return ChatTurn(reply, recalled, events, m)

    def new_session(self) -> None:
        """Forget the short-term conversation; long-term memory stays."""
        self.messages.clear()
