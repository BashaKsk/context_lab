"""Token counting. Every count records how it was obtained."""

import math
from collections.abc import Iterable, Mapping

from src.schemas.context import CategoryTokens, ContextBlock, ContextCategory, TokenCount

CHARS_PER_TOKEN = 4


def estimate_tokens(text: str) -> TokenCount:
    """Rough count for before a call, when no provider figure exists yet."""
    return TokenCount(value=math.ceil(len(text) / CHARS_PER_TOKEN), method="approximate")


def totals_by_category(blocks: Iterable[ContextBlock]) -> tuple[CategoryTokens, ...]:
    sums: dict[ContextCategory, int] = {}
    for block in blocks:
        sums[block.category] = sums.get(block.category, 0) + block.tokens.value
    return tuple(
        CategoryTokens(category=category, tokens=TokenCount(value=sums[category]))
        for category in ContextCategory
        if category in sums
    )


def scale_to_total(split: Iterable[CategoryTokens], exact_total: int) -> tuple[CategoryTokens, ...]:
    """Stretch an estimated split so it adds up to the provider's exact total.

    The parts stay labelled as estimates: only their sum is exact.
    """
    parts = {item.category: item.tokens.value for item in split}
    estimated_total = sum(parts.values())
    if estimated_total == 0:
        return tuple(split)
    raw = {category: value * exact_total / estimated_total for category, value in parts.items()}
    scaled = _round_to_sum(raw, exact_total)
    return tuple(
        CategoryTokens(category=category, tokens=TokenCount(value=value))
        for category, value in scaled.items()
    )


def _round_to_sum(raw: Mapping[ContextCategory, float], total: int) -> dict[ContextCategory, int]:
    """Largest-remainder rounding, so the rounded parts still sum to `total`."""
    rounded = {category: math.floor(value) for category, value in raw.items()}
    leftover = total - sum(rounded.values())
    by_remainder = sorted(raw, key=lambda category: raw[category] - rounded[category], reverse=True)
    for category in by_remainder[:leftover]:
        rounded[category] += 1
    return rounded
