"""Keeps the originals of whatever leaves a context window, so nothing is lost for good."""

import hashlib
import threading
from collections.abc import Collection
from dataclasses import dataclass, field
from datetime import UTC, datetime

from src.events.tokens import estimate_tokens
from src.schemas.context import Trust

PREFIX = "sp://"
PAGE_CHARACTERS = 4_000


@dataclass(frozen=True)
class ScratchEntry:
    ref: str
    label: str
    content: str
    trust: Trust  # carried over: untrusted text stays untrusted
    area: str
    reason: str
    created_at: datetime = field(default_factory=lambda: datetime.now(UTC))

    @property
    def tokens(self):
        return estimate_tokens(self.content)


class Scratchpad:
    """A plain dictionary per session. Each agent task has its own area."""

    def __init__(self, max_entries: int = 500) -> None:
        self._entries: dict[str, ScratchEntry] = {}
        self._max = max_entries
        self._lock = threading.Lock()

    def put(self, content: str, *, area: str, label: str, trust: Trust, reason: str) -> str:
        """The same text in the same area always gets the same reference."""
        digest = hashlib.sha256(content.encode()).hexdigest()[:8]
        ref = f"{PREFIX}{area}/{digest}"
        with self._lock:
            self._entries.setdefault(ref, ScratchEntry(ref, label, content, trust, area, reason))
            while len(self._entries) > self._max:
                self._entries.pop(next(iter(self._entries)))
        return ref

    def get(self, ref: str, areas: Collection[str] | None = None) -> ScratchEntry | None:
        """`areas` limits what may be read. A reference outside them looks like a missing one."""
        with self._lock:
            entry = self._entries.get(ref.strip())
        return entry if entry and (areas is None or entry.area in areas) else None

    def entries(self, areas: Collection[str] | None = None) -> list[ScratchEntry]:
        with self._lock:
            return [entry for entry in self._entries.values() if areas is None or entry.area in areas]
