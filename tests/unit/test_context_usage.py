from src.schemas.context import BlockRef, CategoryTokens, ContextCategory, TokenCount
from src.ui.visualizations.context_usage import contents_html, short, usage_html


def test_short_numbers():
    assert [short(n) for n in (114, 1_250, 16_000)] == ["114", "1.2K", "16K"]


def test_shares_are_of_the_limit():
    split = [CategoryTokens(category=ContextCategory.SYSTEM, tokens=TokenCount(value=4_000))]
    html = usage_html(4_000, 16_000, split)
    assert "25% used" in html and "4K / 16K" in html and "75.0%" in html


def test_over_the_limit_leaves_no_free_space_and_an_empty_window_works():
    split = [CategoryTokens(category=ContextCategory.HISTORY, tokens=TokenCount(value=8_000))]
    html = usage_html(8_000, 4_000, split)
    assert "200% used" in html and "width:100.00%" in html and "0.0%" in html
    assert "0% used" in usage_html(0, 4_000, ())


def test_labels_from_documents_cannot_add_markup():
    block = BlockRef(
        block_id="b",
        category=ContextCategory.RETRIEVED,
        label="<img src=x>",
        preview="",
        tokens=TokenCount(value=5),
        trust="untrusted",
    )
    assert "<img" not in contents_html([block])
