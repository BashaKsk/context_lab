"""Builds events from measurements, so callers cannot report made-up timings."""

import time
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from typing import Any
from uuid import uuid4

from src.events.models import AgentEvent, Event, EventBase

Sink = Callable[[Event], Any]


class RunCancelled(Exception):
    """Raised to stop at a safe point after the user cancels."""


class Span:
    """One timed piece of work. Emits `started` on entry and exactly one end event."""

    def __init__(
        self, emitter: "EventEmitter", event_type: type[EventBase], step: str, fields: dict[str, Any]
    ):
        self._emitter = emitter
        self._type = event_type
        self._step = step
        self._fields = fields
        self._span_id = f"sp_{uuid4().hex[:12]}"
        self._start = time.perf_counter()
        self.closed = False
        self._emit("started")

    def elapsed_ms(self) -> float:
        return round((time.perf_counter() - self._start) * 1000, 2)

    def finish(self, status: str = "completed", **updates: Any) -> None:
        if self.closed:
            raise RuntimeError(f"span '{self._step}' already ended")
        self.closed = True
        self._fields.update(updates)
        self._emit(status, duration_ms=self.elapsed_ms())

    def _emit(self, status: str, **extra: Any) -> None:
        self._emitter.emit(self._type, self._step, self._span_id, status=status, **self._fields, **extra)


class EventEmitter:
    def __init__(
        self, sink: Sink, *, run_id: str, session_id: str, agent_name: str, namespace: tuple[str, ...] = ()
    ):
        self._sink = sink
        self._run_id = run_id
        self._session_id = session_id
        self._agent_name = agent_name
        self._namespace = namespace

    def emit(
        self, event_type: type[EventBase], step: str, span_id: str, *, status: str, **fields: Any
    ) -> None:
        attempt = fields.get("attempt", 1)
        key = "|".join(
            [
                self._run_id,
                *self._namespace,
                self._agent_name,
                event_type.__name__,
                step,
                status,
                str(attempt),
            ]
        )
        self._sink(
            event_type(
                run_id=self._run_id,
                session_id=self._session_id,
                agent_name=self._agent_name,
                step=step,
                namespace=self._namespace,
                span_id=span_id,
                status=status,
                dedupe_key=key,
                **fields,
            )
        )

    @contextmanager
    def span(self, event_type: type[EventBase], step: str, **fields: Any) -> Iterator[Span]:
        """End as `failed` if the body raises, or `completed` if it did not say otherwise."""
        span = Span(self, event_type, step, fields)
        try:
            yield span
        except RunCancelled:
            if not span.closed:
                span.finish("cancelled")
            raise
        except Exception as error:
            if not span.closed:
                detail = {"error": type(error).__name__} if "error" in event_type.model_fields else {}
                span.finish("failed", **detail)
            raise
        if not span.closed:
            span.finish()

    def point(self, event_type: type[EventBase], step: str, *, status: str, **fields: Any) -> None:
        """Something without a duration, such as a skipped step or a save."""
        self.emit(event_type, step, f"sp_{uuid4().hex[:12]}", status=status, **fields)

    def agent_step(self, step: str, explanation: str):
        return self.span(AgentEvent, step, explanation=explanation)
