"""Mnemo: self-updating long-term memory for LLM agents."""

from mnemo.config import Settings
from mnemo.memory import Memory, MemoryEvent
from mnemo.store import MemoryRecord

__all__ = ["Memory", "MemoryEvent", "MemoryRecord", "Settings"]
__version__ = "0.1.0"
