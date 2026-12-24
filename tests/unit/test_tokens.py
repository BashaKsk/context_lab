import pytest

from src.events.tokens import estimate_tokens, scale_to_total
from src.schemas.context import CategoryTokens, ContextCategory, TokenCount


def split(*values):
    return [
        CategoryTokens(category=category, tokens=TokenCount(value=value))
        for category, value in zip(ContextCategory, values, strict=False)
    ]


def test_estimates_are_labelled():
    count = estimate_tokens("abcde")
    assert (count.value, count.is_estimate, str(count)) == (2, True, "~2")
    assert str(TokenCount(value=1200, method="provider_usage")) == "1,200"


@pytest.mark.parametrize("total", [0, 1, 7, 100, 99_999])
def test_scaled_split_adds_up_exactly_and_stays_an_estimate(total):
    scaled = scale_to_total(split(3, 3, 1), total)
    assert sum(item.tokens.value for item in scaled) == total
    assert all(item.tokens.is_estimate for item in scaled)


def test_empty_split_is_left_alone():
    assert scale_to_total(split(0, 0), 50) == tuple(split(0, 0))
