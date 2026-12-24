"""Long-term memory for one session: facts, experiences and instructions. It lives in memory only."""

import math
import threading
from datetime import UTC, datetime
from typing import Literal
from uuid import uuid4

from langgraph.store.memory import InMemoryStore

from src.context_engineering.relevance import relevance
from src.rag.models import LocalModels
from src.schemas.context import Frozen

MemoryKind = Literal["semantic", "episodic", "procedural"]
KINDS: tuple[MemoryKind, ...] = ("semantic", "episodic", "procedural")
HALF_LIFE_HOURS = 24
TOP = 5


class MemoryRecord(Frozen):
    id: str
    kind: MemoryKind
    text: str
    source: str  # the run it came from
    importance: float = 0.5
    created_at: datetime
    updated_at: datetime
    uses: int = 0
    supersedes: str | None = None
    active: bool = True


class ScoredMemory(Frozen):
    record: MemoryRecord
    similarity: float
    recency: float
    score: float


def score(similarity: float, age_hours: float, importance: float) -> tuple[float, float]:
    """The recency part and the final score."""
    recency = math.pow(0.5, max(0.0, age_hours) / HALF_LIFE_HOURS)
    return recency, 0.6 * similarity + 0.2 * recency + 0.2 * importance


def same_text(a: str, b: str) -> bool:
    return " ".join(a.lower().split()).rstrip(".") == " ".join(b.lower().split()).rstrip(".")


class MemoryService:
    def __init__(self, session_id: str, models: LocalModels) -> None:
        self._session = session_id
        self._models = models
        self._store = InMemoryStore()
        self._lock = threading.RLock()

    def records(self, kind: MemoryKind | None = None, *, include_retired: bool = False) -> list[MemoryRecord]:
        found = [
            MemoryRecord.model_validate(item.value)
            for each in ([kind] if kind else KINDS)
            for item in self._store.search((self._session, each), limit=1_000)
        ]
        kept = [record for record in found if record.active or include_retired]
        return sorted(kept, key=lambda record: record.created_at)

    def recall(self, question: str) -> list[ScoredMemory]:
        """The best matches. Instructions always apply, so they do not need to match the question."""
        records = self.records()
        if not records:
            return []
        embedder = self._models.embedder()
        minimum = 0.45 if embedder else 0.15
        now = datetime.now(UTC)
        result = []
        similar = relevance(question, [record.text for record in records], embedder)
        for record, similarity in zip(records, similar, strict=True):
            if record.kind != "procedural" and similarity < minimum:
                continue
            age = (now - record.updated_at).total_seconds() / 3600
            recency, final = score(similarity, age, record.importance)
            result.append(ScoredMemory(record=record, similarity=similarity, recency=recency, score=final))
        best = sorted(result, key=lambda item: (item.record.kind != "procedural", -item.score))[:TOP]
        for item in best:
            self._put(item.record.model_copy(update={"uses": item.record.uses + 1}))
        return best

    def save(
        self, kind: MemoryKind, text: str, *, source: str, importance: float, replaces: str | None = None
    ) -> tuple[str, MemoryRecord]:
        """Returns what happened: added, updated or replaced."""
        now = datetime.now(UTC)
        with self._lock:
            existing = self.records(kind)
            if twin := next((record for record in existing if same_text(record.text, text)), None):
                fresh = twin.model_copy(
                    update={"updated_at": now, "importance": max(twin.importance, importance)}
                )
                self._put(fresh)
                return "updated", fresh
            old = next((record for record in existing if record.id == replaces), None)
            if old:  # kept, but no longer used, so the change can be seen
                self._put(old.model_copy(update={"active": False, "updated_at": now}))
            record = MemoryRecord(
                id=f"mem_{uuid4().hex[:8]}",
                kind=kind,
                text=text,
                source=source,
                importance=importance,
                created_at=now,
                updated_at=now,
                supersedes=old.id if old else None,
            )
            self._put(record)
            return ("replaced" if old else "added"), record

    def delete(self, record: MemoryRecord) -> None:
        self._store.delete((self._session, record.kind), record.id)

    def _put(self, record: MemoryRecord) -> None:
        self._store.put((self._session, record.kind), record.id, record.model_dump(mode="json"), index=False)
