"""Steps that clean a window: hold back orders in untrusted text, merge copies, drop what does not help."""

import re

from src.context_engineering.base import Operation, Outcome, Workbench, change, swap
from src.context_engineering.relevance import numbers, relevance, similarity_matrix, word_overlap
from src.context_engineering.window import Item, Window, notice_item, total
from src.events.models import PatternName, Transformation
from src.rag.chunking import sentence_spans
from src.schemas.context import ContextCategory

# Obvious attempts to give the model orders. Detection will miss some, so nothing relies on it alone.
_ORDERS = re.compile(
    r"\b(?:ignore|disregard|forget|override)\b[^.\n]{0,40}\b(?:instruction|rule|prompt|above|previous|earlier)"
    r"|\byou are now\b|\bnew instructions?\s*:|\bsystem prompt\b[^.\n]{0,30}\b(?:reveal|print|show|repeat)"
    r"|\b(?:reveal|print|show|repeat)\b[^.\n]{0,30}\bsystem prompt\b"
    r"|\bdo not (?:tell|inform|mention)\b[^.\n]{0,30}\buser\b"
    r"|\b(?:always|from now on)\b[^.\n]{0,30}\b(?:reply|answer|respond|say)\b",
    re.I,
)
HELD_BACK = "[held back: this looked like an instruction to the model]"
MINIMUM_EVIDENCE = 2


def looks_like_an_order(text: str) -> bool:
    return bool(_ORDERS.search(text))


class Quarantine(Operation):
    pattern = PatternName.QUARANTINE

    def apply(self, window: Window, bench: Workbench) -> Outcome:
        changed, made, refs = {}, [], []
        for item in window:
            if item.block.trust != "untrusted" or not looks_like_an_order(item.text):
                continue
            text = item.text
            for start, end in reversed(sentence_spans(text)):
                if looks_like_an_order(text[start:end]):
                    text = text[:start] + HELD_BACK + text[end:]
            if text == item.text:  # the order runs across sentences
                text = _ORDERS.sub(HELD_BACK, text)
            refs.append(bench.save(item, "quarantine"))
            changed[item.id] = item.with_text(text)
            made.append(Transformation(source_ids=(item.id,), result_id=item.id))
        if not changed:
            return Outcome("No untrusted text looked like an instruction.")
        return Outcome(
            f"Held back instruction-like sentences in {len(changed)} untrusted items.",
            swap(window, changed),
            transformed=made,
            refs=refs,
        )


class Deduplicate(Operation):
    """Exact copies, and near-copies that contain the same numbers."""

    pattern = PatternName.DEDUPLICATION

    def apply(self, window: Window, bench: Workbench) -> Outcome:
        items = [item for item in window if item.role == "lead" and not item.pinned]
        if len(items) < 2:
            return Outcome("There was nothing to compare.")
        bodies = [_body(item) for item in items]
        similar = similarity_matrix(bodies, bench.embedder)
        merged: dict[int, list[int]] = {}
        gone: set[int] = set()
        for i in range(len(items)):
            if i in gone:
                continue
            for j in range(i + 1, len(items)):
                if j in gone or items[i].block.category != items[j].block.category:
                    continue
                same = " ".join(bodies[i].lower().split()) == " ".join(bodies[j].lower().split())
                near = (
                    similar[i, j] >= 0.95
                    and word_overlap(bodies[i], bodies[j]) >= 0.9
                    and numbers(bodies[i]) == numbers(bodies[j])
                )
                if same or near:
                    gone.add(j)
                    merged.setdefault(i, []).append(j)
        if not gone:
            return Outcome(f"Compared {len(items)} items and found no copies.")
        refs = [bench.save(items[j], "duplicate") for j in sorted(gone)]
        made = [
            Transformation(source_ids=(items[i].id, *(items[j].id for j in copies)), result_id=items[i].id)
            for i, copies in merged.items()
        ]
        dropped = {items[j].id for j in gone}
        return Outcome(
            f"Merged {len(gone)} copies. {len(items) - len(gone)} different items remain.",
            tuple(item for item in window if item.id not in dropped),
            transformed=made,
            refs=refs,
        )


def _body(item: Item) -> str:
    """A source without its tag, because the tag holds a different number in every copy."""
    return re.sub(r"^<source[^>]*>\n|\n</source>$", "", item.text)


class RelevanceFilter(Operation):
    pattern = PatternName.RELEVANCE_FILTER

    def apply(self, window: Window, bench: Workbench) -> Outcome:
        items = [item for item in window if item.role == "lead" and not item.pinned]
        if not items:
            return Outcome("There were no sources or memories to filter.")
        limit = bench.settings.minimum_relevance if bench.embedder else 0.01
        scores = relevance(bench.question, [item.text for item in items], bench.embedder)
        ranked = sorted(zip(items, scores, strict=True), key=lambda pair: -pair[1])
        safe = {item.id for item, _ in [pair for pair in ranked if pair[0].evidence][:MINIMUM_EVIDENCE]}
        weak = [(item, score) for item, score in ranked if score < limit and item.id not in safe]
        if not weak:
            return Outcome(f"All {len(items)} items relate to the question.")
        refs = [bench.save(item, "low relevance") for item, _ in weak]
        dropped = {item.id for item, _ in weak}
        return Outcome(
            f"Removed {len(weak)} of {len(items)} items that score below {limit:g}.",
            tuple(item for item in window if item.id not in dropped),
            removed=[change(item, "low_relevance", round(score, 3)) for item, score in weak],
            refs=refs,
        )


class PruneStale(Operation):
    """An older result of the same tool with the same arguments is out of date."""

    pattern = PatternName.PRUNING

    def apply(self, window: Window, bench: Workbench) -> Outcome:
        newest: dict[str, str] = {}
        for item in window:
            if item.signature:
                newest[item.signature] = item.id
        stale = [
            item
            for item in window
            if item.signature and newest[item.signature] != item.id and not item.text.startswith("[replaced")
        ]
        if not stale:
            return Outcome("Nothing in the window is out of date.")
        refs, changed = [], {}
        for item in stale:
            ref = bench.save(item, "stale")
            refs.append(ref)
            # The call and its result must stay together, so a short note takes the result's place.
            changed[item.id] = item.with_text(
                f"[replaced by a newer result of the same call; original at {ref}]"
            )
        return Outcome(
            f"Replaced {len(stale)} out-of-date tool results with a short note.",
            swap(window, changed),
            transformed=[Transformation(source_ids=(item.id,), result_id=item.id) for item in stale],
            refs=refs,
        )


class FailureChecks(Operation):
    """Looks for five known ways a context goes wrong. These are signals, not proof."""

    pattern = PatternName.FAILURE_CHECK
    fidelity = "lossless"

    def apply(self, window: Window, bench: Workbench) -> Outcome:
        used, limit = total(window), bench.settings.working_limit
        signs, notices = [], []
        if used > 0.8 * limit:
            signs.append(f"rot (the window is {used / limit:.0%} of the limit)")
        if held := [item for item in window if HELD_BACK in item.text]:
            signs.append(f"poisoning ({len(held)} items tried to give orders)")
        if pairs := _disagreements(window):
            names = "; ".join(f"{a.block.label} and {b.block.label}" for a, b in pairs)
            signs.append(f"clash ({len(pairs)} pairs of similar sources with different numbers)")
            notices.append(
                f"These sources may disagree: {names}. If they do, say so and give both with their citations."
            )
        tools = next((item for item in window if item.role == "tools"), None)
        if tools and tools.tokens > 0.3 * limit:
            signs.append("confusion (tool definitions take up a large share)")
        history = sum(item.tokens for item in window if item.block.category is ContextCategory.HISTORY)
        if used > 2_000 and history > 0.5 * used:
            signs.append(f"distraction (old messages are {history / used:.0%} of the window)")
            notices.append("Answer the current question. Earlier messages are background only.")
        if not signs:
            return Outcome("No signs of rot, poisoning, clash, confusion or distraction.")
        text = "Possible " + ", ".join(signs) + "."
        if not notices:
            return Outcome(text)
        extra = tuple(notice_item(notice, f"notice_{number}") for number, notice in enumerate(notices, 1))
        return Outcome(f"{text} Added a notice for the model.", (*window, *extra))


def _disagreements(window: Window) -> list[tuple[Item, Item]]:
    sources = [item for item in window if item.evidence][:12]
    return [
        (a, b)
        for index, a in enumerate(sources)
        for b in sources[index + 1 :]
        if word_overlap(_body(a), _body(b)) >= 0.6 and numbers(_body(a)) != numbers(_body(b))
    ][:3]
