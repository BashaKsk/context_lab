"""Our LangChain middleware for the specialist agents.

Every model call gets a freshly built context window, and every tool call is checked, approved and recorded.
The agent's own message list is never edited.
"""

import json
import logging
from typing import Any

from langchain.agents.middleware import AgentMiddleware
from langchain_core.messages import ToolMessage
from langgraph.errors import GraphBubbleUp
from langgraph.types import interrupt

from src.context_engineering.window import message_items, system_item, tools_item
from src.events.emitter import EventEmitter, RunCancelled
from src.events.models import ApprovalEvent, ToolCallEvent
from src.events.tokens import estimate_tokens
from src.graphs.context import RunContext
from src.schemas.agents import Decision, TaskBrief
from src.tools.catalog import REGISTRY, TOOL_PROBLEMS

logger = logging.getLogger(__name__)

MODEL_CALLS = 8
TOOL_CALLS = 12
LAST_CALL = "This is your last step: do not call tools. Give your finding now, and say what is still missing."


class ObservedAgent(AgentMiddleware):
    def __init__(self, context: RunContext, emitter: EventEmitter, brief: TaskBrief, prompt: str) -> None:
        super().__init__()
        self._context = context
        self._board = context.board
        self._emitter = emitter
        self._brief = brief
        self._prompt = prompt

    # Model calls

    def wrap_model_call(self, request, handler):
        self._context.check_cancelled()
        number = self._board.next(f"{self._brief.id}:model")
        emitter = self._emitter.within(f"call{number}")
        offered = self._board.offered[self._brief.id]
        tools = [tool for tool in request.tools if tool.name in offered]
        out_of_room = self._board.limit_reached is not None
        is_last = number >= MODEL_CALLS or out_of_room or self._tool_calls() >= TOOL_CALLS
        window = [
            system_item(self._prompt),
            *([system_item(LAST_CALL, "last_call", "Step limit")] if is_last else []),
            tools_item(tools),
            *message_items(request.messages, "Task"),
        ]
        area = f"{self._context.run_id}-{self._brief.id}"
        engine = self._context.engine(emitter, self._brief.objective, area)
        (system, *messages), blocks = engine.prepare(tuple(window))
        final = request.override(
            messages=messages,
            system_message=system,
            tools=tools,
            tool_choice="none" if is_last else None,
        )
        responses = []

        def call():
            response = handler(final)
            responses.append(response)
            return response.result[0]

        self._context.caller(emitter, "worker").around(self._brief.agent, blocks, call)
        return responses[-1]

    def _tool_calls(self) -> int:
        return self._board.count(f"{self._brief.id}:tools")

    # Tool calls

    def wrap_tool_call(self, request, handler):
        self._context.check_cancelled()
        call = request.tool_call
        name, arguments = call["name"], call["args"]
        signature = f"{self._brief.id}|{name}|{json.dumps(arguments, sort_keys=True, default=str)}"
        if name not in self._board.offered[self._brief.id]:
            return self._refuse(
                call, "That tool was not offered for this task. Use find_tools if you need it."
            )
        if self._board.seen(signature):
            return self._refuse(
                call, "You already made exactly this call. Use its result, or change something."
            )
        spec = REGISTRY[name]
        # An email could try to smuggle private text into a search, so with Gmail connected each one is shown first.
        covered = spec.ask_once and name in self._board.approved and self._context.mail is None
        if spec.needs_approval and not covered:
            decision = self._ask(call, spec.needs_approval)
            if decision.choice == "reject":
                return self._refuse(call, "The user said no to this action. Carry on without it.")
            if decision.choice == "edit":
                arguments = decision.arguments
                request = request.override(tool_call={**call, "args": arguments})
            self._board.approved.add(name)
        self._board.once(signature)
        self._board.next(f"{self._brief.id}:tools")
        return self._run(request, handler, name, arguments, attempts=2 if spec.can_retry else 1)

    def _ask(self, call: dict[str, Any], reason: str) -> Decision:
        """Pause the graph. When the user has answered, LangGraph runs this step again from its start."""
        emitter = self._emitter.within(call["id"])
        fields = {"action": call["name"], "arguments": json.dumps(call["args"])}
        if self._board.once(f"asked {call['id']}"):
            emitter.point(
                ApprovalEvent, "approval", status="started", decision="waiting", explanation=reason, **fields
            )
        answer = Decision.model_validate(
            interrupt(
                {
                    "agent": self._brief.agent,
                    "action": call["name"],
                    "arguments": call["args"],
                    "reason": reason,
                }
            )
        )
        emitter.point(
            ApprovalEvent,
            "approval",
            status="skipped" if answer.choice == "reject" else "completed",
            decision=answer.choice,
            explanation={
                "approve": "You approved it.",
                "edit": "You changed it, then approved it.",
                "reject": "You said no.",
            }[answer.choice],
            **fields,
        )
        return answer

    def _run(self, request, handler, name: str, arguments: dict, attempts: int):
        call_id = request.tool_call["id"]
        emitter = self._emitter.within(call_id)
        for attempt in range(1, attempts + 1):
            with emitter.span(
                ToolCallEvent,
                name,
                tool_name=name,
                arguments=json.dumps(arguments, default=str),
                attempt=attempt,
            ) as span:
                try:
                    result = handler(request)
                except (GraphBubbleUp, RunCancelled):
                    raise
                except TOOL_PROBLEMS as problem:
                    message = str(problem)
                except Exception as error:
                    logger.warning("tool %s failed: %s", name, type(error).__name__)
                    message = f"The tool did not work ({type(error).__name__})."
                else:
                    failed = getattr(result, "status", None) == "error"
                    span.finish(
                        "failed" if failed else "completed",
                        output_tokens=estimate_tokens(result.text),
                        error="The arguments did not fit the tool." if failed else None,
                    )
                    return result
                span.finish("failed", error=message)
        return ToolMessage(content=message, name=name, tool_call_id=call_id, status="error")

    def _refuse(self, call: dict[str, Any], why: str) -> ToolMessage:
        self._board.next(f"{self._brief.id}:tools")
        self._emitter.within(call["id"]).point(
            ToolCallEvent,
            call["name"],
            status="skipped",
            tool_name=call["name"],
            arguments=json.dumps(call["args"], default=str),
            error=why,
        )
        return ToolMessage(content=why, name=call["name"], tool_call_id=call["id"], status="error")
