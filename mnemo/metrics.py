"""Per-turn telemetry: where the time and tokens go, and how good recall was.

Stored in SQLite next to the audit log, so the web app's analytics tab can chart it.
"""

from __future__ import annotations

import os
import sqlite3
import threading
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from typing import Any

_SCHEMA = """
CREATE TABLE IF NOT EXISTS turns (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    user_id TEXT NOT NULL,
    created_at TEXT NOT NULL,
    recall_ms REAL, reply_ms REAL, extract_ms REAL, decide_ms REAL,
    tokens INTEGER,
    recalled INTEGER, top_score REAL, mean_score REAL,
    facts INTEGER, adds INTEGER, updates INTEGER, deletes INTEGER
);
CREATE INDEX IF NOT EXISTS idx_turns_user ON turns(user_id);
"""

FIELDS = (
    "recall_ms", "reply_ms", "extract_ms", "decide_ms", "tokens", "recalled", "top_score",
    "mean_score", "facts", "adds", "updates", "deletes",
)


@dataclass
class TurnMetrics:
    user_id: str
    recall_ms: float = 0.0
    reply_ms: float = 0.0
    extract_ms: float = 0.0
    decide_ms: float = 0.0
    tokens: int = 0
    recalled: int = 0
    top_score: float | None = None
    mean_score: float | None = None
    facts: int = 0
    adds: int = 0
    updates: int = 0
    deletes: int = 0
    created_at: str = field(
        default_factory=lambda: datetime.now(timezone.utc).isoformat(timespec="seconds")
    )

    @property
    def total_ms(self) -> float:
        return self.recall_ms + self.reply_ms + self.extract_ms + self.decide_ms

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


class MetricsLog:
    def __init__(self, path: str = ":memory:"):
        if path != ":memory:":
            os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
        self._conn = sqlite3.connect(path, check_same_thread=False)
        self._conn.row_factory = sqlite3.Row
        self._lock = threading.Lock()
        with self._lock:
            self._conn.executescript(_SCHEMA)

    def record(self, m: TurnMetrics) -> None:
        cols = ("user_id", "created_at") + FIELDS
        values = tuple(getattr(m, c) for c in cols)
        with self._lock:
            self._conn.execute(
                f"INSERT INTO turns ({', '.join(cols)}) VALUES ({', '.join('?' for _ in cols)})", values
            )
            self._conn.commit()

    def for_user(self, user_id: str, limit: int = 500) -> list[dict[str, Any]]:
        with self._lock:
            rows = self._conn.execute(
                "SELECT * FROM turns WHERE user_id = ? ORDER BY id DESC LIMIT ?", (user_id, limit)
            ).fetchall()
        return [dict(r) for r in reversed(rows)]
