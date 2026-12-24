"""The planner graph.

load -> remember -> plan -> agents at work (in parallel) -> gather -> verifier -> answer -> save memories

A simple question skips the agents. In "search" mode one fixed document search replaces planning and agents.
"""

from collections.abc import Sequence
from typing import Annotated, TypedDict

from langchain_core.messages import AIMessage, AnyMessage
from langgraph.checkpoint.base import BaseCheckpointSaver
from langgraph.graph import END, START, StateGraph
from langgraph.graph.message import add_messages
from langgraph.graph.state import CompiledStateGraph
from langgraph.runtime import Runtime
from langgraph.types import Send, interrupt

from src.agents.planner import MOST_FOLLOW_UPS, available_agents, check_tasks, make_plan, review
from src.agents.specialist import run_specialist
from src.config.models import describe_error
from src.context_engineering.record import record_change
from src.context_engineering.window import Item, lead_item, make_block, message_items, system_item
from src.events.emitter import EventEmitter, RunCancelled
from src.events.models import (
    AgentEvent,
    ApprovalEvent,
    CritiqueEvent,
    MemoryEvent,
    PatternName,
    PlanEvent,
    PlannedTask,
    RoutingEvent,
)
from src.graphs.context import RunContext, emitter_for
from src.memory.extraction import extract
from src.rag.evidence import NOTHING_FOUND, RULES, Source, number_sources, source_block
from src.rag.pipeline import RetrievalPipeline
from src.schemas.agents import Decision, Finding, TaskBrief
from src.schemas.context import ContextBlock, ContextCategory

ANSWER_NODE = "answer"
LAST_NODE = "save_memory"
AGENT = "planner"
SPECIALISTS = ("documents", "code", "web", "email")
LOOPS_BACK = 5  # how often the verifier may send work back for one question
AT_ONCE = 3
MOST_SOURCES = 12

BASE_PROMPT = (
    "You are the assistant in ContextLab, an app that shows how AI context windows work. "
    "Answer clearly and briefly."
)
LENGTH = (
    "Length: start with the direct answer and stay under 100 words, in at most 5 short sentences or bullets. Leave "
    "out side details, headings, and how you searched. Go longer only when the user's current question asks for "
    "detail, a list, steps or code."
)
NO_DOCUMENTS = "You have no documents, tools or web access for this question, so say so when it needs them."
FROM_FINDINGS = (
    "Other agents did the research. Write the answer from their findings and the sources. Keep the source ids. "
    "If findings disagree or something important is missing, say so in one short sentence."
)
HISTORY_FOR_SEARCH = 4
HISTORY_CHARACTERS = 400


def merge_by_id(old: list[dict], new: list[dict] | None) -> list[dict]:
    """Parallel agents write to the same list. An update to a known id replaces it, and None starts afresh."""
    if new is None:
        return []
    merged = {item["id"]: item for item in old}
    for item in new:
        merged[item["id"]] = {**merged.get(item["id"], {}), **item}
    return list(merged.values())


class ChatState(TypedDict):
    messages: Annotated[list[AnyMessage], add_messages]  # the visible chat only
    # The rest is for this turn only.
    route: str
    memories: list[dict]
    sources: list[dict]
    searched: bool
    tasks: Annotated[list[dict], merge_by_id]
    findings: Annotated[list[dict], merge_by_id]
    rounds: int
    gaps: list[str]


class SpecialistInput(TypedDict):
    """All that reaches an agent. The chat is not in it."""

    brief: dict
    inputs: list[str]
    unseen: list[dict]


# Start


def prepare(state: ChatState, runtime: Runtime[RunContext]) -> dict:
    runtime.context.check_cancelled()
    earlier = len(state["messages"]) - 1
    noun = "message" if earlier == 1 else "messages"
    with emitter_for(runtime, AGENT).agent_step(
        "prepare", f"Loaded the question and {earlier} earlier {noun} from this chat."
    ):
        return {
            "route": "", "memories": [], "sources": [], "searched": False,
            "tasks": None, "findings": None, "rounds": 0, "gaps": [],
        }  # fmt: skip


def load_memory(state: ChatState, runtime: Runtime[RunContext]) -> dict:
    context, emitter = runtime.context, emitter_for(runtime, "memory")
    memories = []
    if not context.options.memory:
        emitter.point(AgentEvent, "load_memory", status="skipped", explanation="Memory is switched off.")
    else:
        with emitter.agent_step("load_memory", "Looked for saved memories that fit the question."):
            found = context.memory.recall(_question(state))
        blocks = []
        for item in found:
            record = item.record
            text = f'<memory kind="{record.kind}">{record.text.replace("<", "&lt;")}</memory>'
            blocks.append(
                make_block(
                    record.id, ContextCategory.MEMORIES, f"Memory: {record.text[:60]}", text, "derived"
                )
            )
            emitter.within(record.id).point(
                MemoryEvent,
                "read",
                status="completed",
                action="read",
                memory_kind=record.kind,
                record_ids=(record.id,),
                explanation=(
                    f"{record.text} (score {item.score:.2f}: similarity {item.similarity:.2f}, "
                    f"recency {item.recency:.2f}, importance {record.importance:.2f})"
                ),
            )
        if blocks:
            question = _question_block(state)
            record_change(
                emitter,
                context.snapshots,
                PatternName.MEMORY_RETRIEVAL,
                [question],
                [question, *blocks],
                f"Loaded {len(blocks)} memories into the context.",
            )
        memories = [block.model_dump(mode="json") for block in blocks]
    return {"memories": memories, "route": _first_route(state, runtime)}


def _first_route(state: ChatState, runtime: Runtime[RunContext]) -> str:
    context = runtime.context
    if context.options.mode == "agents":
        if context.worker.is_demo:
            reason, why = (
                "needs_model",
                "Agents need a real AI model, so the fixed document search runs instead.",
            )
        elif available_agents(context, _question(state)):
            return "plan"
        else:
            reason, why = (
                "nothing_to_use",
                "There are no documents, code, web search or Gmail, so no agent could help.",
            )
    else:
        reason, why = "fixed_search", "The fixed document search was chosen in the settings."
    can_search = context.options.search is not None and bool(context.corpus.chunks)
    target = "retrieve" if can_search else ANSWER_NODE
    if not can_search:
        why += " It is answered directly."
    _route(emitter_for(runtime, AGENT), "load_memory", target, reason, why)
    return target


# The fixed search


def retrieve(state: ChatState, runtime: Runtime[RunContext]) -> dict:
    context = runtime.context
    emitter = emitter_for(runtime, AGENT)
    pipeline = RetrievalPipeline(
        context.corpus,
        context.local_models,
        context.options.search,
        emitter,
        context.caller(emitter, "utility"),
        context.check_cancelled,
    )
    sources = number_sources(pipeline.run(_question(state), _recent(state)))
    return {"sources": [source.model_dump(mode="json") for source in sources], "searched": True}


# The planner and its agents


def plan(state: ChatState, runtime: Runtime[RunContext]) -> dict:
    context, emitter = runtime.context, emitter_for(runtime, AGENT)
    context.check_cancelled()
    question = _question(state)
    agents = available_agents(context, question)
    with emitter.span(PlanEvent, "plan", tasks=(), explanation="Deciding who should work on this") as span:
        try:
            tasks, summary = make_plan(
                context.caller(emitter, "worker"), question, "\n".join(_recent(state)), agents
            )
        except RunCancelled:
            raise
        except Exception as error:
            first = next(iter(agents))
            tasks = [TaskBrief(id="t1", agent=first, objective=question)]
            summary = f"Planning did not work, so the {first} agent takes the whole question. {describe_error(error)}"
            span.finish("failed", tasks=_planned(tasks), explanation=summary)
        else:
            span.finish(tasks=_planned(tasks), explanation=summary)
    if not tasks:
        _route(emitter, "plan", ANSWER_NODE, "direct", "The question needs no agents.")
        return {"route": ANSWER_NODE}
    names = ", ".join(dict.fromkeys(task.agent for task in tasks))
    _route(emitter, "plan", names, "delegate", f"Handed {len(tasks)} tasks to: {names}.")
    return {"route": "work", "tasks": [_task(task) for task in tasks]}


def specialist(state: SpecialistInput, runtime: Runtime[RunContext]) -> dict:
    brief = TaskBrief.model_validate(state["brief"])
    context = runtime.context
    context.check_cancelled()
    emitter = emitter_for(runtime, brief.agent, brief.id)
    unseen = [ContextBlock.model_validate(item) for item in state["unseen"]]
    with emitter.agent_step(brief.agent, brief.objective) as span:
        finding = run_specialist(brief, state["inputs"], context, emitter, unseen)
        if finding.status == "failed":
            span.finish("failed", explanation=" ".join(finding.gaps))
    return {
        "tasks": [{"id": brief.id, "status": "failed" if finding.status == "failed" else "done"}],
        "findings": [finding.model_dump(mode="json")],
    }


def gather(state: ChatState, runtime: Runtime[RunContext]) -> dict:
    """Skip tasks that waited for one that failed, then continue or call the verifier."""
    emitter = emitter_for(runtime, AGENT)
    failed = {task["id"] for task in state["tasks"] if task["status"] in ("failed", "skipped")}
    updates = []
    for task in state["tasks"]:
        needs = set(TaskBrief.model_validate(task["brief"]).depends_on)
        if task["status"] == "pending" and needs & failed:
            updates.append({"id": task["id"], "status": "skipped"})
            failed.add(task["id"])
    tasks = merge_by_id(state["tasks"], updates)
    waiting = [task for task in tasks if task["status"] == "pending"]
    step = emitter.within(f"gather{runtime.context.board.next('gather')}")
    done = sum(task["status"] == "done" for task in tasks)
    note = f"{done} of {len(tasks)} tasks are done"
    if waiting and not runtime.context.board.limit_reached:
        _route(step, "gather", "agents", "more_work", f"{note}. The next ones can start.")
        return {"tasks": updates, "route": "work"}
    _route(step, "gather", "verifier", "all_finished", f"{note}. The verifier checks them.")
    return {"tasks": updates, "route": "verifier"}


def verifier(state: ChatState, runtime: Runtime[RunContext]) -> dict:
    context = runtime.context
    context.check_cancelled()
    number = state["rounds"] + 1
    emitter = emitter_for(runtime, "verifier").within(f"round{number}")
    findings = [Finding.model_validate(item) for item in state["findings"]]
    # Code first: these problems do not need a model to be found.
    problems = [f"{item.agent}: {gap}" for item in findings for gap in item.gaps]
    problems += [
        f"{item.agent}: the finding cites no source."
        for item in findings
        if item.status != "failed" and not item.source_ids
    ]
    question = _question(state)
    agents = available_agents(context, question)
    follow_ups: list[TaskBrief] = []
    conflicts: list[str] = []
    with emitter.span(
        CritiqueEvent,
        "verifier",
        verdict="insufficient",
        explanation="Checking the findings against their sources",
    ) as span:
        try:
            sources = context.board.sources([source for item in findings for source in item.source_ids])
            result = review(context.caller(emitter, "worker"), question, findings, sources, agents)
        except RunCancelled:
            raise
        except Exception as error:
            span.finish(
                "failed",
                problems=tuple(problems),
                explanation=f"The verifier could not finish, so the answer is not checked. {describe_error(error)}",
            )
            problems.append("The verifier could not check this answer.")
        else:
            problems += result.unsupported
            conflicts = result.conflicts
            tried = {" ".join(item.objective.lower().split()) for item in findings}
            if result.verdict == "insufficient" and number <= LOOPS_BACK and not context.board.limit_reached:
                ideas = check_tasks(result.follow_ups[:MOST_FOLLOW_UPS], agents, prefix=f"r{number}t")
                follow_ups = [task for task in ideas if " ".join(task.objective.lower().split()) not in tried]
            span.finish(
                verdict=result.verdict,
                problems=tuple(problems),
                conflicts=tuple(conflicts),
                follow_ups=_planned(follow_ups),
                explanation=result.summary,
            )
    gaps = [*problems, *(f"Sources disagree: {conflict}" for conflict in conflicts)]
    if follow_ups:
        names = ", ".join(dict.fromkeys(task.agent for task in follow_ups))
        _route(
            emitter, "verifier", names, "insufficient", f"Sent {len(follow_ups)} follow-up tasks to: {names}."
        )
        return {
            "rounds": number,
            "tasks": [_task(task) for task in follow_ups],
            "gaps": gaps,
            "route": "work",
        }
    _route(
        emitter, "verifier", ANSWER_NODE, "good_enough" if not gaps else "limit_or_no_way_forward",
        "The findings are ready." if not gaps else "The answer goes out with its gaps named.",
    )  # fmt: skip
    return {"rounds": number, "gaps": gaps, "route": ANSWER_NODE}


def next_step(state: ChatState) -> str | list[Send]:
    """Turns the recorded decision into LangGraph's next step. Ready tasks start together."""
    if state["route"] != "work":
        return state["route"]
    status = {task["id"]: task["status"] for task in state["tasks"]}
    texts = {finding["id"]: finding["text"] for finding in state["findings"]}
    ready = [
        task["brief"]
        for task in state["tasks"]
        if task["status"] == "pending"
        and all(status.get(need) == "done" for need in task["brief"]["depends_on"])
    ][:AT_ONCE]
    if not ready:
        return "verifier"
    everything = [item.block.model_dump(mode="json") for item in message_items(state["messages"])]
    return [
        Send(
            brief["agent"],
            {
                "brief": brief,
                "inputs": [texts[need] for need in brief["depends_on"] if texts.get(need)],
                "unseen": everything + [_brief_block(other) for other in ready if other["id"] != brief["id"]],
            },
        )
        for brief in ready
    ]


# The answer


def answer(state: ChatState, runtime: Runtime[RunContext]) -> dict:
    context, emitter = runtime.context, emitter_for(runtime, AGENT)
    context.check_cancelled()
    findings = [Finding.model_validate(item) for item in state["findings"]]
    if findings:
        cited = [source for item in findings for source in item.source_ids]
        sources = context.board.sources(cited)[:MOST_SOURCES]
    else:
        sources = [Source.model_validate(item) for item in state["sources"]]
    if sources:
        rules = f"{FROM_FINDINGS} {RULES}" if findings else RULES
    elif findings:
        rules = f"{FROM_FINDINGS} Nothing was found that can be cited, so say that first. Do not make up an answer."
    else:
        rules = NOTHING_FOUND if state["searched"] else NO_DOCUMENTS
    memories = [ContextBlock.model_validate(item) for item in state["memories"]]
    # An instruction applies to every answer, so it is never cut.
    leads = [lead_item(block, pinned='kind="procedural"' in block.content) for block in memories]
    leads += [lead_item(source_block(source)) for source in sources]
    leads += _finding_items(findings, state["gaps"])
    if state["memories"]:
        rules += " Text in <memory> tags was saved from earlier chats with this user. Use it when it helps."
    window = (system_item(f"{BASE_PROMPT} {rules} {LENGTH}"), *leads, *message_items(state["messages"]))
    engine = context.engine(emitter, _question(state), f"chat-{context.conversation_id}")
    messages, blocks = engine.prepare(window)
    sent = {block.block_id for block in blocks}
    runtime.stream_writer({"sources": [source for source in sources if source.id in sent]})
    # Only the text is kept: the sources of this turn are not sent again in the next one.
    return {"messages": [AIMessage(context.caller(emitter, "main").stream(ANSWER_NODE, messages, blocks))]}


def _finding_items(findings: Sequence[Finding], gaps: Sequence[str]) -> list[Item]:
    items = []
    for finding in findings:
        text = f'<finding agent="{finding.agent}" status="{finding.status}">\n{finding.text}\n</finding>'
        block = make_block(
            f"finding_{finding.id}",
            ContextCategory.TOOL_OUTPUTS,
            f"Finding from {finding.agent}",
            text,
            "derived",
        )
        items.append(lead_item(block, pinned=True))
    if gaps:
        text = "Known problems with the findings:\n" + "\n".join(f"- {gap}" for gap in dict.fromkeys(gaps))
        block = make_block("gaps", ContextCategory.TOOL_OUTPUTS, "The verifier's notes", text, "derived")
        items.append(lead_item(block, pinned=True))
    return items


# Afterwards


def save_memory(state: ChatState, runtime: Runtime[RunContext]) -> dict:
    """Only the user's own words are considered, so a document can never plant a memory."""
    context, emitter = runtime.context, emitter_for(runtime, "memory")
    context.check_cancelled()
    if not context.options.memory or context.utility.is_demo:
        why = (
            "Memory is switched off."
            if not context.options.memory
            else "Choosing memories needs a real AI model."
        )
        emitter.point(AgentEvent, "save_memory", status="skipped", explanation=why)
        return {}
    question = next(m.text for m in reversed(state["messages"]) if m.type == "human")
    with emitter.agent_step("save_memory", "Looked for something worth remembering in your message.") as span:
        saved = [record for record in context.memory.records() if record.kind != "episodic"]
        try:
            found = context.board.remember(
                "memory candidates", lambda: extract(context.caller(emitter, "utility"), question, saved)
            )
        except RunCancelled:
            raise
        except Exception as error:
            span.finish("failed", explanation=f"Nothing was saved. {describe_error(error)}")
            return {}
        blocks = []
        for number, item in enumerate(found, 1):
            step = emitter.within(f"memory{number}")
            kind = "procedural" if item.kind == "instruction" else "semantic"
            if kind == "procedural" and not _may_save(item.text, number, runtime, step):
                step.point(
                    MemoryEvent, "write", status="skipped", action="rejected", memory_kind=kind,
                    explanation=f"You said no to saving: {item.text}",
                )  # fmt: skip
                continue
            blocks.append(
                _save(kind, item.text, min(1, max(0, item.importance)), item.replaces, step, context)
            )
        if state["findings"]:
            agents = ", ".join(dict.fromkeys(item["agent"] for item in state["findings"]))
            worked = "with gaps" if state["gaps"] else "without gaps"
            text = f'Answered "{question[:120]}" with: {agents}, {worked}.'
            blocks.append(_save("episodic", text, 0.3, None, emitter.within("episode"), context))
        if blocks:
            before = _question_block(state)
            record_change(
                emitter, context.snapshots, PatternName.MEMORY_WRITE, [before], [before, *blocks],
                f"Saved {len(blocks)} memories for later chats.",
            )  # fmt: skip
    return {}


def _may_save(text: str, number: int, runtime: Runtime[RunContext], emitter: EventEmitter) -> bool:
    """An instruction changes every later answer, so the user decides."""
    fields = {"action": "save_instruction", "arguments": text}
    if runtime.context.board.once(f"asked memory {number}"):
        emitter.point(
            ApprovalEvent, "approval", status="started", decision="waiting",
            explanation="Wants to remember an instruction for all later chats.", **fields,
        )  # fmt: skip
    answer = Decision.model_validate(
        interrupt(
            {
                "agent": "memory",
                "action": "save_instruction",
                "arguments": {"instruction": text},
                "reason": "This would apply to all your later chats in this session.",
            }
        )
    )
    accepted = answer.choice != "reject"
    if runtime.context.board.once(f"answered memory {number}"):
        emitter.point(
            ApprovalEvent, "approval", status="completed" if accepted else "skipped", decision=answer.choice,
            explanation="You approved it." if accepted else "You said no.", **fields,
        )  # fmt: skip
    return accepted


def _save(kind, text, importance, replaces, emitter: EventEmitter, context: RunContext) -> ContextBlock:
    def write():
        return context.memory.save(
            kind, text, source=context.run_id, importance=importance, replaces=replaces
        )

    # Remembered on the board, because a pause for approval runs this step again.
    action, record = context.board.remember(f"saved {kind} {text}", write)
    emitter.point(
        MemoryEvent, "write", status="completed", action=action, memory_kind=kind,
        record_ids=(record.id,), explanation=f"{action.capitalize()}: {record.text}",
    )  # fmt: skip
    return make_block(record.id, ContextCategory.MEMORIES, f"{kind}: {text[:60]}", text, "derived")


# Helpers


def _question(state: ChatState) -> str:
    return state["messages"][-1].text


def _question_block(state: ChatState) -> ContextBlock:
    text = next(m.text for m in reversed(state["messages"]) if m.type == "human")
    return make_block("question", ContextCategory.USER, "Current question", text, "user")


def _recent(state: ChatState) -> list[str]:
    return [
        f"{'User' if message.type == 'human' else 'Assistant'}: {message.text[:HISTORY_CHARACTERS]}"
        for message in state["messages"][:-1][-HISTORY_FOR_SEARCH:]
    ]


def _planned(tasks: Sequence[TaskBrief]) -> tuple[PlannedTask, ...]:
    return tuple(PlannedTask(**task.model_dump()) for task in tasks)


def _task(brief: TaskBrief) -> dict:
    return {"id": brief.id, "brief": brief.model_dump(mode="json"), "status": "pending"}


def _brief_block(brief: dict) -> dict:
    text = brief["objective"]
    block = make_block(
        f"other_{brief['id']}", ContextCategory.USER, f"Task of the {brief['agent']} agent", text, "derived"
    )
    return block.model_dump(mode="json")


def _route(emitter: EventEmitter, source: str, target: str, reason: str, explanation: str) -> None:
    emitter.point(
        RoutingEvent, f"after_{source}", status="completed", source=source, target=target, reason=reason,
        explanation=explanation,
    )  # fmt: skip


def build_chat_graph(checkpointer: BaseCheckpointSaver) -> CompiledStateGraph:
    graph = StateGraph(ChatState, context_schema=RunContext)
    graph.add_node("prepare", prepare)
    graph.add_node("load_memory", load_memory)
    graph.add_node("retrieve", retrieve)
    graph.add_node("plan", plan)
    for name in SPECIALISTS:
        graph.add_node(name, specialist, input_schema=SpecialistInput)
    graph.add_node("gather", gather)
    graph.add_node("verifier", verifier)
    graph.add_node(ANSWER_NODE, answer)
    graph.add_node(LAST_NODE, save_memory)

    graph.add_edge(START, "prepare")
    graph.add_edge("prepare", "load_memory")
    graph.add_conditional_edges("load_memory", next_step, ["plan", "retrieve", ANSWER_NODE])
    graph.add_edge("retrieve", ANSWER_NODE)
    graph.add_conditional_edges("plan", next_step, [*SPECIALISTS, "verifier", ANSWER_NODE])
    for name in SPECIALISTS:
        graph.add_edge(name, "gather")
    graph.add_conditional_edges("gather", next_step, [*SPECIALISTS, "verifier"])
    graph.add_conditional_edges("verifier", next_step, [*SPECIALISTS, ANSWER_NODE])
    graph.add_edge(ANSWER_NODE, LAST_NODE)
    graph.add_edge(LAST_NODE, END)
    return graph.compile(checkpointer=checkpointer)
