"""Vector store for memories, backed by Qdrant (embedded on disk, in memory, or a server)."""

from __future__ import annotations

import os
import threading
import uuid
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from typing import Any


def _now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


@dataclass
class MemoryRecord:
    id: str
    text: str
    user_id: str
    created_at: str
    updated_at: str
    score: float | None = None

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


class QdrantStore:
    def __init__(
        self,
        dim: int,
        collection: str = "mnemo_memories",
        *,
        url: str | None = None,
        api_key: str | None = None,
        path: str | None = ":memory:",
        client: Any = None,
    ):
        from qdrant_client import QdrantClient, models

        self._models = models
        if client is None:
            if url:
                client = QdrantClient(url=url, api_key=api_key)
            elif path in (None, ":memory:"):
                client = QdrantClient(location=":memory:")
            else:
                os.makedirs(path, exist_ok=True)
                client = QdrantClient(path=path)
        self.client = client
        self.collection = collection
        # Streamlit serves each visitor on its own thread; the embedded client is not thread-safe.
        self._lock = threading.RLock()
        self.dim = dim

        if not client.collection_exists(collection):
            client.create_collection(
                collection_name=collection,
                vectors_config=models.VectorParams(size=dim, distance=models.Distance.COSINE),
            )
            if url:  # payload indexes only matter on a real server
                client.create_payload_index(
                    collection_name=collection,
                    field_name="user_id",
                    field_schema=models.PayloadSchemaType.KEYWORD,
                )

    # -- helpers -----------------------------------------------------------------
    def _user_filter(self, user_id: str):
        m = self._models
        return m.Filter(must=[m.FieldCondition(key="user_id", match=m.MatchValue(value=user_id))])

    @staticmethod
    def _to_record(point: Any) -> MemoryRecord:
        p = point.payload or {}
        return MemoryRecord(
            id=str(point.id),
            text=p.get("text", ""),
            user_id=p.get("user_id", ""),
            created_at=p.get("created_at", ""),
            updated_at=p.get("updated_at", ""),
            score=getattr(point, "score", None),
        )

    # -- CRUD --------------------------------------------------------------------
    def insert(self, text: str, vector: list[float], user_id: str) -> MemoryRecord:
        now = _now()
        record = MemoryRecord(str(uuid.uuid4()), text, user_id, now, now)
        self._upsert(record, vector)
        return record

    def update(self, memory_id: str, text: str, vector: list[float]) -> MemoryRecord | None:
        existing = self.get(memory_id)
        if existing is None:
            return None
        record = MemoryRecord(memory_id, text, existing.user_id, existing.created_at, _now())
        self._upsert(record, vector)
        return record

    def _upsert(self, record: MemoryRecord, vector: list[float]) -> None:
        payload = {
            "text": record.text,
            "user_id": record.user_id,
            "created_at": record.created_at,
            "updated_at": record.updated_at,
        }
        with self._lock:
            self.client.upsert(
                collection_name=self.collection,
                points=[self._models.PointStruct(id=record.id, vector=vector, payload=payload)],
            )

    def get(self, memory_id: str) -> MemoryRecord | None:
        with self._lock:
            points = self.client.retrieve(self.collection, ids=[memory_id], with_payload=True)
        return self._to_record(points[0]) if points else None

    def delete(self, memory_id: str) -> None:
        with self._lock:
            self.client.delete(
                collection_name=self.collection,
                points_selector=self._models.PointIdsList(points=[memory_id]),
            )

    def search(self, vector: list[float], user_id: str, limit: int = 5) -> list[MemoryRecord]:
        with self._lock:
            result = self.client.query_points(
                collection_name=self.collection,
                query=vector,
                query_filter=self._user_filter(user_id),
                limit=limit,
                with_payload=True,
            )
        return [self._to_record(p) for p in result.points]

    def list(self, user_id: str, limit: int = 1000) -> list[MemoryRecord]:
        with self._lock:
            points, _ = self.client.scroll(
                collection_name=self.collection,
                scroll_filter=self._user_filter(user_id),
                limit=limit,
                with_payload=True,
            )
        records = [self._to_record(p) for p in points]
        return sorted(records, key=lambda r: r.created_at)

    def delete_user(self, user_id: str) -> None:
        with self._lock:
            self.client.delete(
                collection_name=self.collection,
                points_selector=self._models.FilterSelector(filter=self._user_filter(user_id)),
            )
