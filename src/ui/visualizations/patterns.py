"""One picture per context technique, drawn from a single recorded event.

Nothing is calculated here beyond layout: every label, count and reason comes from the event or its snapshot.
"""

from collections.abc import Callable, Sequence
from html import escape

from src.context_engineering.cleaning import HELD_BACK
from src.events.models import ContextOperationEvent, PatternName
from src.events.snapshots import SnapshotStore
from src.schemas.context import BlockRef

STYLE = """<style>
.pat{display:flex;gap:10px;align-items:center;font-size:12.5px;color:#1f2937;flex-wrap:wrap}
.pat .col{display:flex;flex-direction:column;gap:4px;flex:1 1 0;min-width:130px}
.pat .zone{border:1px dashed #cbd5e1;border-radius:8px;padding:6px;background:#fbfcfd}
.pat .cards{display:flex;flex-wrap:wrap;gap:4px}
.pat .card{border:1px solid #94a3b8;border-radius:6px;padding:3px 7px;background:#fff;overflow-wrap:anywhere}
.pat .card small,.pat h6{color:#4b5563;font-size:11px;font-weight:400;margin:0;padding:0}
.pat h6{font-weight:600;padding-bottom:3px}
.pat .gone{background:#f1f5f9;color:#64748b;border-style:dashed;text-decoration:line-through}
.pat .gone small{display:block;text-decoration:none}
.pat .new{background:#dcfce7;border-color:#16a34a}
.pat .moved{background:#dbeafe;border-color:#2563eb}
.pat .warn{background:#fff7ed;border:2px solid #ea580c}
.pat .stack{box-shadow:3px 3px 0 #e2e8f0,6px 6px 0 #f1f5f9;margin:0 6px 6px 0}
.pat .arrow{font-size:20px;color:#64748b;flex:0 0 auto}
.pat .bar{height:20px;border-radius:4px;background:#257de0;display:inline-block}
.pat .cut{background:repeating-linear-gradient(45deg,#cbd5e1,#cbd5e1 4px,#f1f5f9 4px,#f1f5f9 8px)}
.pat .text{max-height:170px;overflow:auto;border:1px solid #e5e7eb;border-radius:6px;padding:6px;white-space:pre-wrap}
.pat mark{background:#fde68a;color:inherit}
</style>"""

TITLES: dict[PatternName, str] = {
    PatternName.DEDUPLICATION: "Copies merged",
    PatternName.PRUNING: "Out-of-date content removed",
    PatternName.RELEVANCE_FILTER: "Irrelevant content removed",
    PatternName.EXTRACTION: "Useful passages extracted",
    PatternName.TRUNCATION: "Text cut to fit",
    PatternName.COMPACTION: "Old messages compacted",
    PatternName.SUMMARIZATION: "Long item summarised",
    PatternName.OFFLOADING: "Moved to the scratchpad",
    PatternName.RESTORATION: "Brought back from the scratchpad",
    PatternName.ISOLATION: "Separate context for an agent",
    PatternName.TOOL_SELECTION: "Tools selected",
    PatternName.MEMORY_RETRIEVAL: "Memories loaded",
    PatternName.MEMORY_WRITE: "Memories saved",
    PatternName.BUDGETING: "Token budget",
    PatternName.QUARANTINE: "Instructions held back",
    PatternName.FAILURE_CHECK: "Risk checks",
}


def picture(event: ContextOperationEvent, snapshots: SnapshotStore) -> str | None:
    """HTML for the event, or None when words are enough."""
    draw = _DRAW.get(event.pattern)
    if draw is None or event.status != "completed":
        return None
    return f'{STYLE}<div class="pat">{draw(event, snapshots)}</div>'


def _card(block: BlockRef, kind: str = "", note: str = "") -> str:
    extra = f"<small>{escape(note)}</small>" if note else ""
    return (
        f'<div class="card {kind}" title="{escape(block.preview, quote=True)}">'
        f"{escape(block.label)} <small>{block.tokens}</small>{extra}</div>"
    )


def _zone(title: str, cards: Sequence[str]) -> str:
    body = "".join(cards) or "<small>empty</small>"
    return f'<div class="col zone"><h6>{escape(title)}</h6><div class="cards">{body}</div></div>'


ARROW = '<div class="arrow">→</div>'


def _by_id(blocks: Sequence[BlockRef]) -> dict[str, BlockRef]:
    return {block.block_id: block for block in blocks}


def _merge(event: ContextOperationEvent, snapshots: SnapshotStore) -> str:
    before, after = _by_id(event.input_context.blocks), _by_id(event.output_context.blocks)
    rows = []
    for made in event.transformed:
        sources = [_card(before[item]) for item in made.source_ids if item in before]
        result = _card(after[made.result_id], "new") if made.result_id in after else ""
        rows.append(f'<div class="pat">{_zone(f"{len(sources)} copies", sources)}{ARROW}{result}</div>')
    return "".join(rows)


def _grid(event: ContextOperationEvent, snapshots: SnapshotStore) -> str:
    reasons = {
        item.block_id: item.reason.replace("_", " ")
        + (f", score {item.score:g}" if item.score is not None else "")
        for item in event.removed
    }
    reasons |= {source: "replaced by a newer one" for made in event.transformed for source in made.source_ids}
    cards = [
        _card(block, "gone" if block.block_id in reasons else "", reasons.get(block.block_id, ""))
        for block in event.input_context.blocks
    ]
    return _zone("The window: crossed-out items were removed", cards)


def _highlight(event: ContextOperationEvent, snapshots: SnapshotStore) -> str:
    before = {block.block_id: block for block in snapshots.get(event.input_context.snapshot_id) or ()}
    after = {block.block_id: block for block in snapshots.get(event.output_context.snapshot_id) or ()}
    parts = []
    for made in event.transformed:
        source, result = before.get(made.source_ids[0]), after.get(made.result_id)
        if source is None or result is None:
            continue
        # Looked up in the stored text, because hiding secrets can move character positions.
        text, html = source.content, ""
        for piece in filter(None, (part.strip() for part in result.content.split("[…]"))):
            start = text.find(piece)
            if start < 0:
                continue
            html += f"{escape(text[:start])}<mark>{escape(piece)}</mark>"
            text = text[start + len(piece) :]
        html += escape(text)
        parts.append(
            f'<div class="col"><h6>{escape(source.label)}: {source.tokens} → {result.tokens} tokens</h6>'
            f'<div class="text">{html}</div></div>'
        )
    return "".join(parts) or _shrink(event, snapshots)


def _shrink(event: ContextOperationEvent, snapshots: SnapshotStore) -> str:
    before, after = event.tokens_before.value, event.tokens_after.value
    kept = round(100 * after / before) if before else 100
    return (
        f'<div class="col"><h6>{event.tokens_before} tokens before, {event.tokens_after} after</h6>'
        f'<div style="display:flex"><span class="bar" style="width:{kept}%"></span>'
        f'<span class="bar cut" style="width:{100 - kept}%"></span></div>'
        f"<small>The striped part was cut.</small></div>"
    )


def _condense(event: ContextOperationEvent, snapshots: SnapshotStore) -> str:
    before, after = _by_id(event.input_context.blocks), _by_id(event.output_context.blocks)
    rows = []
    for made in event.transformed:
        sources = [before[item] for item in made.source_ids if item in before]
        result = after.get(made.result_id)
        if not sources or result is None:
            continue
        size = sum(block.tokens.value for block in sources)
        ratio = f"{size / result.tokens.value:.1f}× smaller" if result.tokens.value else ""
        stack = "".join(_card(block, "stack") for block in sources[:6])
        more = f"<small>and {len(sources) - 6} more</small>" if len(sources) > 6 else ""
        rows.append(
            f'<div class="pat"><div class="col">{stack}{more}</div>{ARROW}'
            f'<div class="col">{_card(result, "new", ratio)}</div></div>'
        )
    return "".join(rows)


def _move_out(event: ContextOperationEvent, snapshots: SnapshotStore) -> str:
    before, after = _by_id(event.input_context.blocks), _by_id(event.output_context.blocks)
    moved = {item.block_id: item.detail or "" for item in event.offloaded}
    window = [
        _card(block, "moved" if block.block_id in moved else "", moved.get(block.block_id, ""))
        for block in after.values()
    ]
    pad = [_card(before[item], "moved", ref) for item, ref in moved.items() if item in before]
    return f"{_zone('Context window: a reference is left behind', window)}{ARROW}{_zone('Scratchpad: the full text', pad)}"


def _move_in(event: ContextOperationEvent, snapshots: SnapshotStore) -> str:
    known = {block.block_id for block in event.input_context.blocks}
    window = [
        _card(block, "" if block.block_id in known else "moved") for block in event.output_context.blocks
    ]
    pad = [f'<div class="card moved">{escape(ref)}</div>' for ref in event.scratchpad_refs]
    return f"{_zone('Scratchpad', pad)}{ARROW}{_zone('Context window', window)}"


def _isolate(event: ContextOperationEvent, snapshots: SnapshotStore) -> str:
    inside = [_card(block, "new") for block in event.output_context.blocks]
    left_out = [
        _card(block, "gone") for block in event.input_context.blocks if block.block_id not in event.retained
    ]
    return (
        f"{_zone(f'What the {event.agent_name} agent sees', inside)}{_zone('What it does not see', left_out)}"
    )


def _choose(event: ContextOperationEvent, snapshots: SnapshotStore) -> str:
    chosen = set(event.retained)
    reasons = {item.block_id: item.detail or item.reason.replace("_", " ") for item in event.removed}
    cards = [
        _card(block, "new" if block.block_id in chosen else "gone", reasons.get(block.block_id, ""))
        for block in event.input_context.blocks
    ]
    return _zone(f"The whole registry. Green: the {len(chosen)} tools offered", cards)


def _held(event: ContextOperationEvent, snapshots: SnapshotStore) -> str:
    before = {block.block_id: block for block in snapshots.get(event.input_context.snapshot_id) or ()}
    after = {block.block_id: block for block in snapshots.get(event.output_context.snapshot_id) or ()}
    parts = []
    for made in event.transformed:
        source, result = before.get(made.source_ids[0]), after.get(made.result_id)
        if source is None or result is None:
            continue
        sent = escape(result.content).replace(escape(HELD_BACK), f"<mark>{escape(HELD_BACK)}</mark>")
        parts.append(
            f'<div class="col card warn"><h6>⚠ {escape(source.label)}, as sent</h6><div class="text">{sent}</div></div>'
        )
    return "".join(parts)


def _remember(event: ContextOperationEvent, snapshots: SnapshotStore) -> str:
    known = {block.block_id for block in event.input_context.blocks}
    memories = [_card(block, "new") for block in event.output_context.blocks if block.block_id not in known]
    target = "Context window" if event.pattern is PatternName.MEMORY_RETRIEVAL else "Memory"
    source = "Memory" if event.pattern is PatternName.MEMORY_RETRIEVAL else "This conversation"
    return f"{_zone(source, memories)}{ARROW}{_zone(target, memories)}"


_DRAW: dict[PatternName, Callable[[ContextOperationEvent, SnapshotStore], str]] = {
    PatternName.DEDUPLICATION: _merge,
    PatternName.PRUNING: _grid,
    PatternName.RELEVANCE_FILTER: _grid,
    PatternName.EXTRACTION: _highlight,
    PatternName.TRUNCATION: _shrink,
    PatternName.COMPACTION: _condense,
    PatternName.SUMMARIZATION: _condense,
    PatternName.OFFLOADING: _move_out,
    PatternName.RESTORATION: _move_in,
    PatternName.ISOLATION: _isolate,
    PatternName.TOOL_SELECTION: _choose,
    PatternName.MEMORY_RETRIEVAL: _remember,
    PatternName.MEMORY_WRITE: _remember,
    PatternName.QUARANTINE: _held,
}
