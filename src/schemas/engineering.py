"""Settings and records for context engineering."""

from pydantic import Field

from src.schemas.context import Frozen


class ContextSettings(Frozen):
    """The working limit is a teaching limit. The model itself accepts far more."""

    enabled: bool = True
    working_limit: int = Field(default=16_000, ge=2_000, le=200_000)
    switched_off: frozenset[str] = frozenset()  # names of operations
    offload_above: int = Field(default=1_500, ge=100)  # tokens
    extract_above: int = Field(default=800, ge=100)  # tokens
    minimum_relevance: float = Field(default=0.45, ge=0, le=1)  # with the embedding model
    keep_recent: int = Field(default=4, ge=2)  # newest history messages never compacted

    def runs(self, operation: str) -> bool:
        return self.enabled and operation not in self.switched_off


class CompactionRecord(Frozen):
    """What replaces a run of older messages."""

    covers: tuple[str, ...]  # block ids
    text: str
    scratch_ref: str
