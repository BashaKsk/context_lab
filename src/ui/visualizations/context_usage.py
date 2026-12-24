"""How full the context window is: one thin bar, a row per category, and what is inside each."""

from collections.abc import Sequence
from html import escape

from src.schemas.context import BlockRef, CategoryTokens
from src.ui.visualizations.context_window import CATEGORY_STYLE

_STYLE = """<style>
.usage{font-size:14px;line-height:1.35;color:#1f2937}
.usage .row{display:flex;align-items:center;gap:10px;padding:4px 0}
.usage .row>:nth-child(2){flex:1;min-width:0}
.usage .soft{color:#6b7280}
.usage .num{font-variant-numeric:tabular-nums;white-space:nowrap}
.usage .share{width:48px;text-align:right}
.usage .key{flex:none;width:11px;height:11px;border-radius:3px}
.usage .bar{display:flex;gap:2px;height:7px;margin:5px 0 8px;border-radius:4px;overflow:hidden;background:#e5e7eb}
.usage .bar i{flex:none;height:100%}
.usage hr{border:0;border-top:1px solid #e5e7eb;margin:8px 0}
.usage summary{display:flex;gap:10px;padding:4px 0;cursor:pointer;list-style:none}
.usage summary::-webkit-details-marker{display:none}
.usage summary::before{content:"›";width:11px;text-align:center;color:#6b7280}
.usage details[open] summary::before{content:"⌄"}
.usage summary span:first-child{flex:1}
.usage details .row{padding:2px 0 2px 21px;font-size:13px}
.usage details .row>:first-child{flex:1;min-width:0;overflow-wrap:anywhere}
</style>"""


def short(tokens: int) -> str:
    """16000 -> 16K, 1250 -> 1.2K, 114 -> 114"""
    return f"{tokens / 1_000:.1f}".removesuffix(".0") + "K" if tokens >= 1_000 else str(tokens)


def _row(color: str, name: str, tokens: int, limit: int) -> str:
    return (
        f'<div class="row"><i class="key" style="background:{color}"></i><span class="soft">{name}</span>'
        f'<span class="num soft">{short(tokens)}</span>'
        f'<span class="num share">{tokens / limit:.1%}</span></div>'
    )


def usage_html(used: int, limit: int, split: Sequence[CategoryTokens]) -> str:
    filled = sorted((item for item in split if item.tokens.value), key=lambda item: -item.tokens.value)
    # Over the limit, the bar shows the shares of what was sent instead of running off the edge.
    scale = max(used, limit)
    bar = "".join(
        f'<i style="width:{item.tokens.value / scale:.2%};background:{CATEGORY_STYLE[item.category][1]}"></i>'
        for item in filled
    )
    rows = "".join(
        _row(*reversed(CATEGORY_STYLE[item.category]), item.tokens.value, limit) for item in filled
    )
    return (
        f'{_STYLE}<div class="usage"><div class="row"><b>{used / limit:.0%} used</b><span></span>'
        f'<span class="num soft">{short(used)} / {short(limit)}</span></div>'
        f'<div class="bar">{bar}</div>{rows}<hr>{_row("#e5e7eb", "Free space", max(0, limit - used), limit)}</div>'
    )


def contents_html(blocks: Sequence[BlockRef]) -> str:
    """One line per category with the number of items, opening to the items themselves."""
    groups: dict[str, list[BlockRef]] = {}
    for block in blocks:
        groups.setdefault(CATEGORY_STYLE[block.category][0], []).append(block)
    parts = []
    for name, items in groups.items():
        rows = "".join(
            f'<div class="row"><span>{escape(item.label)}</span>'
            f'<span class="num soft">{short(item.tokens.value)}</span></div>'
            for item in items
        )
        parts.append(
            f'<details><summary><span class="soft">{name}</span><span class="num soft">{len(items)}</span>'
            f"</summary>{rows}</details>"
        )
    return f'{_STYLE}<div class="usage"><hr>{"".join(parts)}</div>'
