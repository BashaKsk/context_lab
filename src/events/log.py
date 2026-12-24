"""The session's ordered record of what happened. The UI reads only from here."""

import threading

from src.events.models import Event, event_adapter
from src.events.redaction import Redactor


class EventLog:
    """Append-only and thread-safe. Nothing gets in without being redacted."""

    def __init__(self, redactor: Redactor, max_events: int = 5000) -> None:
        self._redactor = redactor
        self._max = max_events
        self._events: list[Event] = []
        self._seen: set[str] = set()
        self._next_seq = 1
        self._evicted = 0
        self._lock = threading.Lock()

    def append(self, event: Event) -> Event:
        safe = event_adapter.validate_python(self._redactor.data(event.model_dump(mode="python")))
        with self._lock:
            stored = safe.model_copy(
                update={"seq": self._next_seq, "replayed": safe.dedupe_key in self._seen}
            )
            self._next_seq += 1
            self._seen.add(stored.dedupe_key)
            self._events.append(stored)
            self._evict_oldest_run()
        return stored

    def events(self, run_id: str | None = None, *, include_replayed: bool = False) -> list[Event]:
        with self._lock:
            snapshot = list(self._events)
        return [
            event
            for event in snapshot
            if (run_id is None or event.run_id == run_id) and (include_replayed or not event.replayed)
        ]

    @property
    def evicted(self) -> int:
        return self._evicted

    def __len__(self) -> int:
        with self._lock:
            return len(self._events)

    def _evict_oldest_run(self) -> None:
        """Drop whole runs, oldest first, but never the run being written."""
        while len(self._events) > self._max:
            oldest, current = self._events[0].run_id, self._events[-1].run_id
            if oldest == current:
                return
            kept = [event for event in self._events if event.run_id != oldest]
            self._evicted += len(self._events) - len(kept)
            self._seen -= {event.dedupe_key for event in self._events if event.run_id == oldest}
            self._events = kept
