"""Shared vocabulary for describing what is inside a context window."""

from enum import StrEnum
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator

PREVIEW_LENGTH = 200


class Frozen(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)


class ContextCategory(StrEnum):
    SYSTEM = "system_instructions"
    USER = "user_messages"
    HISTORY = "conversation_history"
    TOOL_DEFINITIONS = "tool_definitions"
    TOOL_OUTPUTS = "tool_outputs"
    RETRIEVED = "retrieved_documents"
    MEMORIES = "memories"


Trust = Literal["system", "user", "derived", "untrusted"]
CountMethod = Literal["provider_usage", "provider_count_api", "approximate"]


class TokenCount(Frozen):
    value: int = Field(ge=0)
    method: CountMethod = "approximate"

    @property
    def is_estimate(self) -> bool:
        return self.method == "approximate"

    def __str__(self) -> str:
        return f"~{self.value:,}" if self.is_estimate else f"{self.value:,}"


class CategoryTokens(Frozen):
    category: ContextCategory
    tokens: TokenCount


class ContextBlock(Frozen):
    """One piece of a context window, with its full text."""

    block_id: str
    category: ContextCategory
    label: str
    content: str
    tokens: TokenCount
    trust: Trust


class BlockRef(Frozen):
    """A block as events carry it: a short preview, never the full text."""

    block_id: str
    category: ContextCategory
    label: str
    preview: str
    tokens: TokenCount
    trust: Trust

    @field_validator("preview")
    @classmethod
    def _one_short_line(cls, value: str) -> str:
        text = " ".join(value.split())
        return text if len(text) <= PREVIEW_LENGTH else text[: PREVIEW_LENGTH - 1] + "…"


class ContextView(Frozen):
    """A context window as events carry it. Full text is in the SnapshotStore."""

    snapshot_id: str
    blocks: tuple[BlockRef, ...]
    totals: tuple[CategoryTokens, ...]
    total: TokenCount
