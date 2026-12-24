"""The chat graph: load the question, search the documents if there are any, then answer.

It follows a fixed order. From Phase 4 an agent decides whether and how to search.
"""

from typing import Annotated, Literal, TypedDict

from langchain_core.messages import AIMessage, AnyMessage, HumanMessage, SystemMessage
from langgraph.checkpoint.base import BaseCheckpointSaver
from langgraph.graph import END, START, StateGraph
from langgraph.graph.message import add_messages
from langgraph.graph.state import CompiledStateGraph
from langgraph.runtime import Runtime

from src.events.tokens import estimate_tokens
from src.graphs.context import RunContext, caller_for, emitter_for
from src.rag.evidence import (
    NOTHING_FOUND,
    RULES,
    Source,
    number_sources,
    question_with_sources,
    source_block,
)
from src.rag.pipeline import RetrievalPipeline
from src.schemas.context import ContextBlock, ContextCategory

ANSWER_NODE = "answer"
AGENT = "assistant"
BASE_PROMPT = (
    "You are the assistant in ContextLab, an app that shows how AI context windows work. "
    "Answer clearly and briefly."
)
NO_DOCUMENTS = "You have no documents, tools or web access for this question, so say so when it needs them."
HISTORY_FOR_SEARCH = 4
HISTORY_CHARACTERS = 400


class ChatState(TypedDict):
    messages: Annotated[list[AnyMessage], add_messages]
    sources: list[dict]  # for this turn only
    searched: bool


def prepare(state: ChatState, runtime: Runtime[RunContext]) -> dict:
    runtime.context.check_cancelled()
    earlier = len(state["messages"]) - 1
    noun = "message" if earlier == 1 else "messages"
    with emitter_for(runtime, AGENT).agent_step(
        "prepare", f"Loaded the question and {earlier} earlier {noun} from this chat."
    ):
        return {"sources": [], "searched": False}


def should_search(state: ChatState, runtime: Runtime[RunContext]) -> Literal["retrieve", "answer"]:
    context = runtime.context
    return "retrieve" if context.search and context.corpus.chunks else "answer"


def retrieve(state: ChatState, runtime: Runtime[RunContext]) -> dict:
    context = runtime.context
    emitter = emitter_for(runtime, AGENT)
    pipeline = RetrievalPipeline(
        context.corpus,
        context.local_models,
        context.search,
        emitter,
        caller_for(runtime, emitter, "utility"),
        context.check_cancelled,
    )
    *earlier, question = state["messages"]
    history = [
        f"{'User' if message.type == 'human' else 'Assistant'}: {message.text[:HISTORY_CHARACTERS]}"
        for message in earlier[-HISTORY_FOR_SEARCH:]
    ]
    sources = number_sources(pipeline.run(question.text, history))
    runtime.stream_writer({"sources": sources})
    return {"sources": [source.model_dump(mode="json") for source in sources], "searched": True}


def answer(state: ChatState, runtime: Runtime[RunContext]) -> dict:
    runtime.context.check_cancelled()
    sources = [Source.model_validate(item) for item in state["sources"]]
    messages, blocks = build_request(state["messages"], sources, state["searched"])
    caller = caller_for(runtime, emitter_for(runtime, AGENT), "main")
    # Only the text is kept: the sources of this turn are not sent again in the next one.
    return {"messages": [AIMessage(caller.stream(ANSWER_NODE, messages, blocks))]}


def build_request(
    history: list[AnyMessage], sources: list[Source], searched: bool
) -> tuple[list[AnyMessage], list[ContextBlock]]:
    """The exact messages for the model, and the same content as labelled blocks."""
    *earlier, question = history
    rules = RULES if sources else NOTHING_FOUND if searched else NO_DOCUMENTS
    prompt = f"{BASE_PROMPT} {rules}"
    evidence = [source_block(source) for source in sources]
    text = question_with_sources(question.text, evidence) if evidence else question.text
    blocks = [_block("system", ContextCategory.SYSTEM, "System instructions", prompt, "system")]
    for number, message in enumerate(earlier, 1):
        own = message.type == "human"
        label, trust = ("Earlier question", "user") if own else ("Earlier reply", "derived")
        blocks.append(_block(f"h{number}", ContextCategory.HISTORY, label, message.text, trust))
    blocks += evidence
    blocks.append(_block("question", ContextCategory.USER, "Current question", question.text, "user"))
    return [SystemMessage(prompt), *earlier, HumanMessage(text)], blocks


def _block(block_id, category, label, text, trust) -> ContextBlock:
    return ContextBlock(
        block_id=block_id,
        category=category,
        label=label,
        content=text,
        tokens=estimate_tokens(text),
        trust=trust,
    )


def build_chat_graph(checkpointer: BaseCheckpointSaver) -> CompiledStateGraph:
    graph = StateGraph(ChatState, context_schema=RunContext)
    graph.add_node("prepare", prepare)
    graph.add_node("retrieve", retrieve)
    graph.add_node(ANSWER_NODE, answer)
    graph.add_edge(START, "prepare")
    graph.add_conditional_edges("prepare", should_search)
    graph.add_edge("retrieve", ANSWER_NODE)
    graph.add_edge(ANSWER_NODE, END)
    return graph.compile(checkpointer=checkpointer)
