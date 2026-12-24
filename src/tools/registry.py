"""Every tool the agents could use, and how a few are chosen for one task."""

from collections.abc import Callable, Sequence
from dataclasses import dataclass, field

from langchain_core.tools import BaseTool, StructuredTool

from src.context_engineering.relevance import relevance
from src.events.emitter import EventEmitter
from src.events.models import ItemChange
from src.graphs.context import RunContext
from src.rag.models import Embedder
from src.schemas.agents import AgentName, TaskBrief

MOST_OFFERED = 4  # besides the ones that are always there


@dataclass(frozen=True)
class ToolKit:
    """What a tool may reach while it works on one task."""

    context: RunContext
    emitter: EventEmitter
    brief: TaskBrief


@dataclass(frozen=True)
class ToolSpec:
    name: str
    description: str  # what it does, when to use it, and when not to
    build: Callable[[ToolKit], Callable[..., str]]
    agents: tuple[AgentName, ...]
    always_offered: bool = False
    needs_approval: str | None = None  # the reason shown to the user
    ask_once: bool = False  # one yes covers the rest of the run
    can_retry: bool = False
    unavailable: Callable[[RunContext], str | None] = field(default=lambda context: None)

    def tool(self, kit: ToolKit) -> BaseTool:
        return StructuredTool.from_function(
            func=self.build(kit), name=self.name, description=self.description
        )


class ToolRegistry:
    def __init__(self, specs: Sequence[ToolSpec]) -> None:
        self._specs = {spec.name: spec for spec in specs}

    def __iter__(self):
        return iter(self._specs.values())

    def __getitem__(self, name: str) -> ToolSpec:
        return self._specs[name]

    def usable(self, agent: AgentName, context: RunContext) -> list[ToolSpec]:
        return [spec for spec in self if agent in spec.agents and spec.unavailable(context) is None]

    def select(
        self, brief: TaskBrief, context: RunContext, embedder: Embedder | None
    ) -> tuple[list[ToolSpec], list[ItemChange]]:
        """The tools to offer, and why each other one was left out."""
        left_out, ranked, chosen = [], [], []
        for spec in self:
            if brief.agent not in spec.agents:
                left_out.append(_reason(spec, "other_agent", "Belongs to another agent"))
            elif why := spec.unavailable(context):
                left_out.append(_reason(spec, "unavailable", why))
            elif spec.always_offered:
                chosen.append(spec)
            else:
                ranked.append(spec)
        scores = relevance(brief.objective, [_searchable(spec) for spec in ranked], embedder)
        order = sorted(zip(ranked, scores, strict=True), key=lambda pair: -pair[1])
        chosen += [spec for spec, _ in order[:MOST_OFFERED]]
        left_out += [
            ItemChange(
                block_id=spec.name,
                reason="less_useful",
                score=round(value, 3),
                detail="Fits the task less well",
            )
            for spec, value in order[MOST_OFFERED:]
        ]
        return chosen, left_out

    def find(self, query: str, agent: AgentName, context: RunContext) -> list[ToolSpec]:
        specs = self.usable(agent, context)
        scores = relevance(query, [_searchable(spec) for spec in specs], None)
        return [spec for spec, value in zip(specs, scores, strict=True) if value > 0][:3]


def _searchable(spec: ToolSpec) -> str:
    return f"{spec.name.replace('_', ' ')}. {spec.description}"


def _reason(spec: ToolSpec, reason: str, detail: str) -> ItemChange:
    return ItemChange(block_id=spec.name, reason=reason, detail=detail)
