"""Keeps the full, redacted text behind each context view."""

import threading
from collections import OrderedDict
from collections.abc import Sequence
from uuid import uuid4

from src.events.redaction import Redactor
from src.events.tokens import totals_by_category
from src.schemas.context import BlockRef, ContextBlock, ContextView, TokenCount


class SnapshotStore:
    def __init__(self, redactor: Redactor, max_snapshots: int = 200) -> None:
        self._redactor = redactor
        self._max = max_snapshots
        self._items: OrderedDict[str, tuple[ContextBlock, ...]] = OrderedDict()
        self._lock = threading.Lock()

    def capture(self, blocks: Sequence[ContextBlock]) -> ContextView:
        """Store a redacted copy and return the light view that events carry."""
        safe = tuple(self._redactor.block(block) for block in blocks)
        snapshot_id = f"snap_{uuid4().hex[:12]}"
        with self._lock:
            self._items[snapshot_id] = safe
            while len(self._items) > self._max:
                self._items.popitem(last=False)
        return ContextView(
            snapshot_id=snapshot_id,
            blocks=tuple(self._ref(block) for block in safe),
            totals=totals_by_category(safe),
            total=TokenCount(value=sum(block.tokens.value for block in safe)),
        )

    def get(self, snapshot_id: str) -> tuple[ContextBlock, ...] | None:
        """None means the snapshot was evicted to stay within the session limit."""
        with self._lock:
            return self._items.get(snapshot_id)

    @staticmethod
    def _ref(block: ContextBlock) -> BlockRef:
        return BlockRef(
            block_id=block.block_id,
            category=block.category,
            label=block.label,
            preview=block.content,
            tokens=block.tokens,
            trust=block.trust,
        )
