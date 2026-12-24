"""What every context operation shares, and the runner that measures them.

An operation only returns a new window. The runner compares it with the old one, so an operation
cannot report on itself.
"""

import logging
import time
from collections.abc import Sequence
from dataclasses import dataclass, field
from typing import ClassVar, Literal

from src.context_engineering.window import Item, Window, total
from src.events.emitter import EventEmitter, RunCancelled
from src.events.model_calls import ModelCaller
from src.events.models import ContextOperationEvent, ItemChange, PatternName, Transformation
from src.events.snapshots import SnapshotStore
from src.rag.models import Embedder
from src.schemas.context import ContextView, TokenCount
from src.schemas.engineering import CompactionRecord, ContextSettings
from src.scratchpad.store import Scratchpad

logger = logging.getLogger(__name__)


class BrokenWindow(Exception):
    """An operation lost, changed or split something without saying so."""


@dataclass
class Workbench:
    """What an operation may use."""

    question: str
    settings: ContextSettings
    scratchpad: Scratchpad
    area: str  # the scratchpad area of this chat or task
    embedder: Embedder | None = None
    caller: ModelCaller | None = None  # None when there is no real model
    records: dict[str, list[CompactionRecord]] = field(default_factory=dict)

    def save(self, item: Item, reason: str) -> str:
        return self.scratchpad.put(
            item.text, area=self.area, label=item.block.label, trust=item.block.trust, reason=reason
        )


@dataclass
class Outcome:
    """An operation's result. `window` is None when it had nothing to do."""

    explanation: str
    window: Window | None = None
    removed: Sequence[ItemChange] = ()
    offloaded: Sequence[ItemChange] = ()
    transformed: Sequence[Transformation] = ()
    refs: Sequence[str] = ()


class Operation:
    pattern: ClassVar[PatternName]
    fidelity: ClassVar[Literal["lossless", "lossy"]] = "lossy"
    recoverable: ClassVar[bool] = True

    def apply(self, window: Window, bench: Workbench) -> Outcome:
        raise NotImplementedError


class OperationRunner:
    def __init__(self, bench: Workbench, emitter: EventEmitter, snapshots: SnapshotStore, window: Window):
        self.window = window
        self._bench = bench
        self._emitter = emitter
        self._snapshots = snapshots
        self._view: ContextView = snapshots.capture([item.block for item in window])

    def run(self, operation: Operation) -> None:
        """A bug in one operation must not end the run: the last good window is kept."""
        if not self._bench.settings.runs(operation.pattern):
            return
        started = time.perf_counter()
        before = self.window
        try:
            outcome = operation.apply(before, self._bench)
            if outcome.window is None or outcome.window == before:
                self._emit(operation, "skipped", self._view, outcome, started)
                return
            check(before, outcome)
        except RunCancelled:
            raise
        except Exception as error:
            logger.warning("%s failed: %s", operation.pattern, type(error).__name__)
            outcome = Outcome("This step did not work, so the context was left as it was.")
            self._emit(operation, "failed", self._view, outcome, started)
            return
        self.window = tuple(outcome.window)
        after = self._snapshots.capture([item.block for item in self.window])
        self._emit(operation, "completed", after, outcome, started)
        self._view = after

    def _emit(self, operation, status: str, after: ContextView, outcome: Outcome, started: float) -> None:
        changed = {item.block_id for item in (*outcome.removed, *outcome.offloaded)}
        changed |= {source for change in outcome.transformed for source in change.source_ids}
        self._emitter.point(
            ContextOperationEvent,
            operation.pattern,
            status=status,
            duration_ms=round((time.perf_counter() - started) * 1000, 2),
            pattern=operation.pattern,
            fidelity=operation.fidelity,
            recoverable=operation.recoverable,
            input_context=self._view,
            output_context=after,
            tokens_before=self._view.total,
            tokens_after=after.total,
            removed=tuple(outcome.removed),
            retained=tuple(block.block_id for block in self._view.blocks if block.block_id not in changed),
            offloaded=tuple(outcome.offloaded),
            transformed=tuple(outcome.transformed),
            scratchpad_refs=tuple(outcome.refs),
            explanation=outcome.explanation,
        )


def check(before: Window, outcome: Outcome) -> None:
    """Every input item must be accounted for exactly once, and nothing protected may change."""
    after = {item.id: item for item in outcome.window}
    if len(after) != len(outcome.window):
        raise BrokenWindow("two items share an id")
    gone = [change.block_id for change in outcome.removed]
    moved = [change.block_id for change in outcome.offloaded]
    made = {source for change in outcome.transformed for source in change.source_ids}
    if len(set(gone)) != len(gone) or len(set(moved)) != len(moved) or set(gone) & (set(moved) | made):
        raise BrokenWindow("an item was counted twice")
    ranks = {"system": 3, "user": 2, "derived": 1, "untrusted": 0}
    for item in before:
        kept = after.get(item.id)
        declared = item.id in made or item.id in moved
        if kept is None and item.id not in gone and not declared:
            raise BrokenWindow("an item disappeared")
        if kept is not None and kept.text != item.text and not declared:
            raise BrokenWindow("an item changed silently")
        if item.pinned and (kept is None or kept.text != item.text) and item.role != "message":
            raise BrokenWindow("a protected item changed")
        if kept is not None and ranks[kept.block.trust] > ranks[item.block.trust]:
            raise BrokenWindow("trust went up")
    groups_before = {item.group for item in before if item.group}
    for group in groups_before:
        members = {item.id for item in before if item.group == group}
        left = members & after.keys()
        if left and left != members:
            raise BrokenWindow("a tool call was separated from its result")


def change(item: Item, reason: str, score: float | None = None, detail: str | None = None) -> ItemChange:
    return ItemChange(block_id=item.id, reason=reason, score=score, detail=detail)


def swap(window: Window, changed: dict[str, Item]) -> Window:
    return tuple(changed.get(item.id, item) for item in window)


def saved_tokens(before: Window, after: Window) -> TokenCount:
    return TokenCount(value=max(0, total(before) - total(after)))
