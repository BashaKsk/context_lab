"""What the agents of one run share.

LangGraph runs a paused step again from its start, so counters and sources live here and not in the step.
"""

import threading
import time
from collections import Counter
from collections.abc import Callable, Sequence
from typing import Any

from src.rag.evidence import Source
from src.schemas.rag import RetrievedChunk


class RunBoard:
    def __init__(self, *, seconds: float, tokens: int) -> None:
        self._lock = threading.RLock()
        self._deadline = time.monotonic() + seconds
        self._max_tokens = tokens
        self._tokens = 0
        self._counts: Counter[str] = Counter()
        self._cache: dict[str, Any] = {}
        self._seen: set[str] = set()
        self._sources: dict[str, Source] = {}  # by content, so the same passage keeps one id
        self.offered: dict[str, set[str]] = {}  # tool names by task
        self.approved: set[str] = set()

    def next(self, name: str) -> int:
        with self._lock:
            self._counts[name] += 1
            return self._counts[name]

    def count(self, name: str) -> int:
        with self._lock:
            return self._counts[name]

    def once(self, name: str) -> bool:
        """True only the first time, so a repeated step does not report itself twice."""
        with self._lock:
            new = name not in self._seen
            self._seen.add(name)
            return new

    def seen(self, name: str) -> bool:
        with self._lock:
            return name in self._seen

    def remember(self, name: str, make: Callable[[], Any]) -> Any:
        """Do costly work once, even if the step around it runs again."""
        with self._lock:
            if name in self._cache:
                return self._cache[name]
        value = make()
        with self._lock:
            return self._cache.setdefault(name, value)

    # Limits

    def spend(self, tokens: int) -> None:
        with self._lock:
            self._tokens += tokens

    def pause(self, seconds: float) -> None:
        """Time spent waiting for the user does not count."""
        with self._lock:
            self._deadline += seconds

    @property
    def limit_reached(self) -> str | None:
        if time.monotonic() > self._deadline:
            return "the time limit for one question"
        if self._tokens > self._max_tokens:
            return "the token limit for one question"
        return None

    # Evidence

    def add_source(
        self,
        kind: str,
        label: str,
        text: str,
        *,
        url: str | None = None,
        found: RetrievedChunk | None = None,
    ) -> Source:
        key = found.chunk.id if found else f"{kind}|{label}|{url}"
        with self._lock:
            if key not in self._sources:
                self._sources[key] = Source(
                    id=f"S{len(self._sources) + 1}", kind=kind, label=label, text=text, url=url, found=found
                )
            return self._sources[key]

    def sources(self, ids: Sequence[str] | None = None) -> list[Source]:
        with self._lock:
            return [source for source in self._sources.values() if ids is None or source.id in ids]
