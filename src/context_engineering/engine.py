"""Runs the context operations in a fixed order and returns what to send.

Safety comes first, so held-back text is never summarised into something that looks trusted. Free steps come
before steps that lose detail or cost a model call. Cutting text is last.
"""

from langchain_core.messages import AnyMessage

from src.context_engineering.base import Operation, OperationRunner, Workbench
from src.context_engineering.cleaning import (
    Deduplicate,
    FailureChecks,
    PruneStale,
    Quarantine,
    RelevanceFilter,
)
from src.context_engineering.shrinking import Compact, Extract, Offload, Summarize, Truncate
from src.context_engineering.window import Window, render, total
from src.events.emitter import EventEmitter
from src.events.models import BudgetEvent, PatternName
from src.events.snapshots import SnapshotStore
from src.events.tokens import totals_by_category
from src.schemas.context import ContextBlock, ContextCategory, TokenCount

CLEANING: tuple[Operation, ...] = (
    Quarantine(),
    Deduplicate(),
    RelevanceFilter(),
    PruneStale(),
    FailureChecks(),
)
SHRINKING: tuple[Operation, ...] = (Extract(), Offload())
FITTING: tuple[Operation, ...] = (Compact(), Summarize(), Truncate())
SWITCHABLE = tuple(operation.pattern for operation in (*CLEANING, *SHRINKING, *FITTING))

# A guide to what is taking more than its part. Unused room can be borrowed.
SHARES = {
    ContextCategory.SYSTEM: 0.10,
    ContextCategory.TOOL_DEFINITIONS: 0.10,
    ContextCategory.MEMORIES: 0.10,
    ContextCategory.HISTORY: 0.25,
    ContextCategory.RETRIEVED: 0.30,
    ContextCategory.TOOL_OUTPUTS: 0.15,
}


class ContextEngine:
    def __init__(self, bench: Workbench, emitter: EventEmitter, snapshots: SnapshotStore) -> None:
        self._bench = bench
        self._emitter = emitter
        self._snapshots = snapshots

    def prepare(self, window: Window) -> tuple[list[AnyMessage], list[ContextBlock]]:
        """The exact messages for the model, and the same content as labelled blocks."""
        if self._bench.settings.enabled:
            runner = OperationRunner(self._bench, self._emitter, self._snapshots, window)
            for operation in (*CLEANING, *SHRINKING):
                runner.run(operation)
            self._budget(runner.window)
            for operation in FITTING:
                runner.run(operation)
            window = runner.window
        return render(window), [item.block for item in window]

    def _budget(self, window: Window) -> None:
        limit, used = self._bench.settings.working_limit, total(window)
        over = [
            split.category.replace("_", " ")
            for split in totals_by_category(item.block for item in window)
            if split.tokens.value > SHARES.get(split.category, 1) * limit
        ]
        if used <= limit:
            action = f"~{used:,} of {limit:,} tokens used, so nothing has to go."
        else:
            action = (
                f"~{used - limit:,} tokens over the limit of {limit:,}, so older or longer items must shrink."
            )
        if over:
            action += f" Over their usual share: {', '.join(over)}."
        self._emitter.point(
            BudgetEvent,
            PatternName.BUDGETING,
            status="completed",
            limit=limit,
            used=TokenCount(value=used),
            action=action,
        )
