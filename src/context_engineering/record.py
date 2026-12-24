"""Records a context change that happens outside the pipeline, such as giving an agent its own window."""

from collections.abc import Sequence

from src.events.emitter import EventEmitter
from src.events.models import ContextOperationEvent, ItemChange, PatternName
from src.events.snapshots import SnapshotStore
from src.schemas.context import ContextBlock


def record_change(
    emitter: EventEmitter,
    snapshots: SnapshotStore,
    pattern: PatternName,
    before: Sequence[ContextBlock],
    after: Sequence[ContextBlock],
    explanation: str,
    *,
    removed: Sequence[ItemChange] = (),
    refs: Sequence[str] = (),
) -> None:
    old, new = snapshots.capture(before), snapshots.capture(after)
    kept = {block.block_id for block in after}
    emitter.point(
        ContextOperationEvent,
        pattern,
        status="completed" if after else "skipped",
        pattern=pattern,
        fidelity="lossless",
        recoverable=True,
        input_context=old,
        output_context=new,
        tokens_before=old.total,
        tokens_after=new.total,
        removed=tuple(removed),
        retained=tuple(block.block_id for block in before if block.block_id in kept),
        scratchpad_refs=tuple(refs),
        explanation=explanation,
    )
