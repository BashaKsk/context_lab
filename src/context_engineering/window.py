"""A context window as a list of items that can be measured, changed and turned back into messages.

The saved chat is never edited. Each model call gets its own window, built fresh.
"""

import json
from collections.abc import Sequence
from dataclasses import dataclass, replace
from typing import Literal

from langchain_core.messages import AIMessage, AnyMessage, HumanMessage, SystemMessage, ToolMessage
from langchain_core.tools import BaseTool
from langchain_core.utils.function_calling import convert_to_openai_tool

from src.config.models import QUESTION_MARK
from src.events.tokens import estimate_tokens
from src.schemas.context import ContextBlock, ContextCategory, Trust

Role = Literal["system", "tools", "lead", "message"]


@dataclass(frozen=True)
class Item:
    """One block, plus what is needed to rebuild the request.

    "lead" items are sources, memories and records. They are placed in front of the question.
    """

    block: ContextBlock
    role: Role
    message: AnyMessage | None = None
    pinned: bool = False
    group: str | None = None  # a tool call and its results, which providers accept only together
    signature: str | None = None  # tool name and arguments, to spot repeats
    evidence: bool = False

    @property
    def id(self) -> str:
        return self.block.block_id

    @property
    def tokens(self) -> int:
        return self.block.tokens.value

    @property
    def text(self) -> str:
        return self.block.content

    def with_text(self, text: str, trust: Trust | None = None) -> "Item":
        update = {"content": text, "tokens": estimate_tokens(text), "trust": trust or self.block.trust}
        return replace(self, block=self.block.model_copy(update=update))


Window = tuple[Item, ...]


def total(window: Sequence[Item]) -> int:
    return sum(item.tokens for item in window)


def make_block(block_id: str, category: ContextCategory, label: str, text: str, trust: Trust) -> ContextBlock:
    return ContextBlock(
        block_id=block_id,
        category=category,
        label=label,
        content=text,
        tokens=estimate_tokens(text),
        trust=trust,
    )


def system_item(text: str, block_id: str = "system", label: str = "System instructions") -> Item:
    return Item(make_block(block_id, ContextCategory.SYSTEM, label, text, "system"), "system", pinned=True)


def notice_item(text: str, block_id: str) -> Item:
    """A warning from our own checks. It is an instruction, so it belongs with the system text."""
    return Item(
        make_block(block_id, ContextCategory.SYSTEM, "Notice from the checks", text, "system"), "system"
    )


def tools_item(tools: Sequence[BaseTool]) -> Item:
    text = json.dumps([convert_to_openai_tool(tool) for tool in tools])
    names = ", ".join(tool.name for tool in tools)
    block = make_block("tools", ContextCategory.TOOL_DEFINITIONS, f"Tools: {names}", text, "system")
    return Item(block, "tools", pinned=True)


def lead_item(block: ContextBlock, *, evidence: bool = False, pinned: bool = False) -> Item:
    return Item(block, "lead", evidence=evidence, pinned=pinned)


def message_items(messages: Sequence[AnyMessage], question_label: str = "Current question") -> list[Item]:
    """The saved messages as items. The newest user message and the newest tool results are pinned."""
    last_human = max((i for i, m in enumerate(messages) if isinstance(m, HumanMessage)), default=-1)
    newest_call = next((m.tool_call_id for m in reversed(messages) if isinstance(m, ToolMessage)), None)
    calls = {
        call["id"]: call for m in messages if isinstance(m, AIMessage) for call in m.tool_calls
    }  # fmt: skip
    groups = {
        call["id"]: message.id or f"calls_{index}"
        for index, message in enumerate(messages)
        if isinstance(message, AIMessage)
        for call in message.tool_calls
    }
    newest_group = groups.get(newest_call) if newest_call else None
    items = []
    for index, message in enumerate(messages):
        block_id = message.id or f"m{index}"
        group = signature = None
        match message:
            case HumanMessage() if index == last_human:
                block = make_block(block_id, ContextCategory.USER, question_label, message.text, "user")
            case HumanMessage():
                block = make_block(
                    block_id, ContextCategory.HISTORY, "Earlier question", message.text, "user"
                )
            case ToolMessage():
                call = calls.get(message.tool_call_id, {"name": message.name or "tool", "args": {}})
                group = groups.get(message.tool_call_id)
                signature = json.dumps([call["name"], call["args"]], sort_keys=True, default=str)
                label = f"Result of {call['name']}"
                block = make_block(block_id, ContextCategory.TOOL_OUTPUTS, label, message.text, "untrusted")
            case AIMessage(tool_calls=[_, *_]):
                group = groups[message.tool_calls[0]["id"]]
                asked = "\n".join(
                    f"{call['name']}({json.dumps(call['args'])})" for call in message.tool_calls
                )
                block = make_block(
                    block_id, ContextCategory.HISTORY, "Tool request", f"{message.text}\n{asked}".strip(), "derived"
                )  # fmt: skip
            case _:
                block = make_block(
                    block_id, ContextCategory.HISTORY, "Earlier reply", message.text, "derived"
                )
        pinned = index == last_human or (group is not None and group == newest_group)
        items.append(Item(block, "message", message, pinned, group, signature))
    return items


def render(window: Sequence[Item]) -> list[AnyMessage]:
    """Turn a window back into the messages for the provider."""
    system = "\n\n".join(item.text for item in window if item.role == "system")
    lead = "\n\n".join(item.text for item in window if item.role == "lead")
    kept = [item for item in window if item.role == "message"]
    last_human = max((i for i, item in enumerate(kept) if isinstance(item.message, HumanMessage)), default=-1)
    messages: list[AnyMessage] = [SystemMessage(system)] if system else []
    for index, item in enumerate(kept):
        message = item.message
        if index == last_human and lead:
            messages.append(HumanMessage(lead + QUESTION_MARK + item.text))
        elif isinstance(message, AIMessage) and message.tool_calls:
            messages.append(message)  # its text and calls are sent as they were
        elif item.text != message.text:
            messages.append(message.model_copy(update={"content": item.text}))
        else:
            messages.append(message)
    return messages
