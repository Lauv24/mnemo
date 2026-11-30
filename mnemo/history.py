"""Append-only SQLite audit log: every change to memory is traceable."""

from __future__ import annotations

import os
import sqlite3
import threading
from datetime import datetime, timezone
from typing import Any

_SCHEMA = """
CREATE TABLE IF NOT EXISTS history (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    memory_id TEXT NOT NULL,
    user_id TEXT NOT NULL,
    event TEXT NOT NULL,
    old_text TEXT,
    new_text TEXT,
    created_at TEXT NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_history_memory ON history(memory_id);
CREATE INDEX IF NOT EXISTS idx_history_user ON history(user_id);
"""


class HistoryLog:
    def __init__(self, path: str = ":memory:"):
        if path != ":memory:":
            os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
        self._conn = sqlite3.connect(path, check_same_thread=False)
        self._conn.row_factory = sqlite3.Row
        self._lock = threading.Lock()
        with self._lock:
            self._conn.executescript(_SCHEMA)

    def record(
        self,
        memory_id: str,
        user_id: str,
        event: str,
        old_text: str | None,
        new_text: str | None,
    ) -> None:
        now = datetime.now(timezone.utc).isoformat(timespec="seconds")
        with self._lock:
            self._conn.execute(
                "INSERT INTO history (memory_id, user_id, event, old_text, new_text, created_at) "
                "VALUES (?, ?, ?, ?, ?, ?)",
                (memory_id, user_id, event, old_text, new_text, now),
            )
            self._conn.commit()

    def for_memory(self, memory_id: str) -> list[dict[str, Any]]:
        return self._query("SELECT * FROM history WHERE memory_id = ? ORDER BY id", (memory_id,))

    def for_user(self, user_id: str, limit: int = 100) -> list[dict[str, Any]]:
        return self._query(
            "SELECT * FROM history WHERE user_id = ? ORDER BY id DESC LIMIT ?", (user_id, limit)
        )

    def _query(self, sql: str, params: tuple) -> list[dict[str, Any]]:
        with self._lock:
            return [dict(row) for row in self._conn.execute(sql, params).fetchall()]
