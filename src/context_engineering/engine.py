"""Runs the five context techniques in a fixed order and returns what to send.

Free steps come before steps that lose detail or cost a model call. Cutting text is last.
"""

from langchain_core.messages import AnyMessage

from src.context_engineering.base import Operation, OperationRunner, Workbench
from src.context_engineering.techniques import Compact, Deduplicate, Extract, Offload, Truncate
from src.context_engineering.window import Window, render
from src.events.emitter import EventEmitter
from src.events.snapshots import SnapshotStore
from src.schemas.context import ContextBlock

TECHNIQUES: tuple[Operation, ...] = (Deduplicate(), Extract(), Offload(), Compact(), Truncate())
SWITCHABLE = tuple(operation.pattern for operation in TECHNIQUES)


class ContextEngine:
    def __init__(self, bench: Workbench, emitter: EventEmitter, snapshots: SnapshotStore) -> None:
        self._bench = bench
        self._emitter = emitter
        self._snapshots = snapshots

    def prepare(self, window: Window) -> tuple[list[AnyMessage], list[ContextBlock]]:
        """The exact messages for the model, and the same content as labelled blocks."""
        if self._bench.settings.enabled:
            runner = OperationRunner(self._bench, self._emitter, self._snapshots, window)
            for operation in TECHNIQUES:
                runner.run(operation)
            window = runner.window
        return render(window), [item.block for item in window]
