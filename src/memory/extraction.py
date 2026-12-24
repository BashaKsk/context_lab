"""Decides what is worth remembering. Only the user's own words can become a memory."""

from typing import Literal

from langchain_core.messages import HumanMessage, SystemMessage
from pydantic import BaseModel, Field

from src.context_engineering.window import make_block
from src.events.model_calls import ModelCaller
from src.memory.service import MemoryRecord
from src.schemas.context import ContextCategory


class Candidate(BaseModel):
    kind: Literal["fact", "instruction"] = Field(
        description="fact: something true about the user or their work. instruction: how they want answers"
    )
    text: str = Field(description="One short sentence that makes sense on its own")
    importance: float = Field(description="0 to 1. How useful this is in later conversations")
    replaces: str | None = Field(
        default=None, description="The id of a saved memory that this corrects, or null"
    )


class Candidates(BaseModel):
    """What to remember. An empty list is normal."""

    memories: list[Candidate]


SYSTEM = (
    "Decide what to remember from the user's message for later conversations. Keep only lasting facts about the "
    "user or their work that the message states, and lasting instructions about how to answer. Do not keep "
    "questions, one-off requests, guesses, passwords or keys. Most messages contain nothing to keep: then return "
    "an empty list. If the message corrects a saved memory, give that memory's id in 'replaces'."
)


def extract(caller: ModelCaller, message: str, saved: list[MemoryRecord]) -> list[Candidate]:
    known = "\n".join(f"{record.id}: {record.text}" for record in saved) or "none"
    request = f"Saved memories:\n{known}\n\nThe user's message:\n{message}"
    blocks = [
        make_block("system", ContextCategory.SYSTEM, "Memory instructions", SYSTEM, "system"),
        make_block("saved", ContextCategory.MEMORIES, "Saved memories", known, "derived"),
        make_block("message", ContextCategory.USER, "The user's message", message, "user"),
    ]
    reply = caller.structured(
        "extract_memories", [SystemMessage(SYSTEM), HumanMessage(request)], blocks, Candidates
    )
    return [item for item in reply.memories if item.text.strip()][:3]
