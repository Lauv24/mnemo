"""A chat agent that recalls memories before replying and learns after replying."""

from __future__ import annotations

from dataclasses import dataclass, field

from mnemo import prompts
from mnemo.llm import LLM
from mnemo.memory import Memory, MemoryEvent
from mnemo.store import MemoryRecord


@dataclass
class ChatTurn:
    reply: str
    recalled: list[MemoryRecord] = field(default_factory=list)
    events: list[MemoryEvent] = field(default_factory=list)


class ChatAgent:
    def __init__(
        self,
        memory: Memory,
        llm: LLM,
        user_id: str,
        *,
        recall_limit: int = 5,
        history_window: int = 20,
    ):
        self.memory = memory
        self.llm = llm
        self.user_id = user_id
        self.recall_limit = recall_limit
        self.history_window = history_window
        self.messages: list[dict[str, str]] = []

    def system_prompt(self, recalled: list[MemoryRecord]) -> str:
        lines = "\n".join(f"- {r.text}" for r in recalled) or "(nothing yet)"
        return prompts.CHAT_SYSTEM.replace("<<memories>>", lines)

    def chat(self, user_message: str, *, learn: bool = True) -> ChatTurn:
        recalled = self.memory.search(user_message, self.user_id, self.recall_limit)
        user = {"role": "user", "content": user_message}
        reply = self.llm.complete(
            [{"role": "system", "content": self.system_prompt(recalled)}]
            + self.messages[-self.history_window :]
            + [user],
            temperature=0.7,
        )
        assistant = {"role": "assistant", "content": reply}
        self.messages += [user, assistant]
        events = self.memory.add([user, assistant], self.user_id) if learn else []
        return ChatTurn(reply, recalled, events)

    def new_session(self) -> None:
        """Forget the short-term conversation; long-term memory stays."""
        self.messages.clear()
