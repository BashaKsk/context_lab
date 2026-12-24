# ContextLab: Agent Orchestration

Status: **proposal, waiting for approval.** **[probed]** and **[docs]** are explained in
[ARCHITECTURE.md](ARCHITECTURE.md).

---

## 1. Shape of the system

The supervisor is a **hand-built LangGraph `StateGraph`**. The specialists are built with LangChain's
**`create_agent`** and called from graph nodes.

- The supervisor's steps are fixed and must be visible: plan, dispatch, gather, review, answer. Explicit nodes
  draw a meaningful graph, and routing can be tested without a model.
- Specialists need an open loop of thinking and tool use, which is what `create_agent` provides, with middleware.

A common alternative is a supervisor agent that calls specialists as tools. It is less code, but routing would
then live inside model output, where it is hard to test and to draw.

```mermaid
flowchart TB
  START([start]) --> intake[intake<br/>validate, reset counters]
  intake --> mem_read[load_memory]
  mem_read --> plan[plan<br/>supervisor]
  plan --> r1{route}
  r1 -- simple --> direct[direct_answer]
  r1 -- tasks --> dispatch[dispatch<br/>next ready tasks]
  dispatch -. Send .-> knowledge[knowledge]
  dispatch -. Send .-> coding[coding]
  dispatch -. Send .-> research[research]
  knowledge --> gather[gather]
  coding --> gather
  research --> gather
  gather --> r2{more tasks ready?}
  r2 -- yes --> dispatch
  r2 -- no --> critic[critic]
  critic --> r3{verdict}
  r3 -- gaps, rounds left --> dispatch
  r3 -- good or limit reached --> synth[synthesize]
  synth --> cite[verify_citations]
  cite --> mem_write[write_memory]
  direct --> mem_write
  mem_write --> END([end])
```

---

## 2. State

### 2.1 Shared (supervisor) state

```python
class SupervisorState(TypedDict):
    messages: Annotated[list[AnyMessage], add_messages]      # user-visible chat only
    question: str
    memories: list[str]                                      # memory record IDs
    plan: Plan | None
    tasks: Annotated[list[TaskState], merge_tasks_by_id]
    findings: Annotated[list[Finding], append_unique_by_id]
    evidence: Annotated[list[Evidence], append_unique_by_id]
    critique: Critique | None
    critic_rounds: int
    usage: Annotated[list[UsageEntry], append_unique_by_id]
    draft: AnswerDraft | None
    status: Literal["running", "partial", "complete", "failed"]
```

Fields written by parallel branches need reducers. Ours match on ID, so a retried or replayed branch replaces its
earlier result and does not add a second copy.

### 2.2 Agent-specific state

```python
class SpecialistState(AgentState):          # AgentState provides messages (the ledger)
    task: TaskBrief
    selected_tools: list[str]
    memory_ids: list[str]
    compactions: list[CompactionRecord]
    retrieval_attempts: int
    evidence: Annotated[list[Evidence], append_unique_by_id]
```

Specialist state never flows back to the supervisor. Only a `Finding` does.

### 2.3 Messages between agents

```python
class TaskBrief(BaseModel):
    id: str
    agent: Literal["knowledge", "coding", "research"]
    objective: str
    success_criteria: list[str]
    depends_on: list[str] = []
    inputs: list[str] = []           # finding IDs or scratchpad references
    max_steps: int = 8

class TaskState(BaseModel):
    brief: TaskBrief
    status: Literal["pending", "running", "done", "failed", "skipped"]
    attempts: int = 0
    error: str | None = None

class Plan(BaseModel):
    mode: Literal["direct", "delegate"]
    tasks: list[TaskBrief]           # at most 5
    summary: str                     # one or two sentences, shown to the user

class Evidence(BaseModel):
    id: str
    kind: Literal["chunk", "code", "web"]
    source: SourceRef                # document and page, repo path and lines, or URL and date
    quote: str                       # verbatim
    relevance: float | None

class Finding(BaseModel):
    id: str; task_id: str; agent: str
    status: Literal["complete", "partial", "failed"]
    claims: list[Claim]              # text plus evidence IDs
    gaps: list[str]
    scratch_refs: list[str]

class Critique(BaseModel):
    verdict: Literal["sufficient", "insufficient"]
    claim_checks: list[ClaimCheck]   # supported, partial, unsupported
    conflicts: list[Conflict]
    follow_ups: list[TaskBrief]      # at most 2
```

### 2.4 Checkpointing

- Each session has its own `InMemorySaver`. Each conversation is one thread ID.
- Custom Pydantic types in state are registered in the serializer's allowlist, because unregistered types will be
  blocked in a future version **[probed]**.
- Specialists use the default per-invocation mode: they inherit the parent's checkpointer, so approvals work inside
  them, and each call starts clean **[docs]**. This is also what makes context isolation real.
- Large text stays out of state. State holds IDs, and the text is in the knowledge base or scratchpad.
- Only the latest conversations are kept. Deleting a chat deletes its thread.

---

## 3. Agents

| Agent | Built as | Model role | Tools |
|---|---|---|---|
| Supervisor | Graph nodes `plan`, `dispatch`, `gather`, `synthesize` | main | none |
| Knowledge | `create_agent` | main, utility for grading | `search_documents`, `get_chunk_context`, `list_documents` |
| Coding | `create_agent` | main | `list_files`, `grep_code`, `search_code`, `read_lines`, `load_github_repo` |
| Research | `create_agent` | main | `web_search` |
| Critic | Graph node with structured output | main | none |
| Memory manager | Service and two graph nodes | utility | none |

Every specialist also has `read_scratchpad`, `list_scratchpad` and `find_tools`.

The **critic is a node, not an agent**. It reviews given evidence and returns a structured verdict. When it needs
more, it asks the supervisor for a follow-up task and does not search on its own. That keeps loops countable.

### 3.1 Supervisor

`plan` makes one structured call. It chooses `direct` for greetings and questions about the conversation itself,
and otherwise lists tasks with dependencies. Code then checks the plan: known agents, no cycles, at most 5 tasks,
and only agents that can work now (no coding task without code loaded, no research without a search key). A bad plan
gets one repair attempt, then falls back to a single knowledge task.

`dispatch` sends every ready task in parallel using `Send`, up to 3 at once. Later tasks wait for the ones they
depend on.

`synthesize` sees the question, claims and quoted evidence, never the agents' raw tool history.

### 3.2 Knowledge agent (agentic RAG)

```mermaid
flowchart LR
  T[Task] --> D{Retrieve?}
  D -- no --> F[Finding]
  D -- yes --> S[Choose strategy] --> R[Retrieve] --> G[Grade evidence]
  G -- enough --> F
  G -- weak --> Q[Refine query or change strategy] --> S
  G -- nothing after 3 tries --> P[Partial finding with gaps]
```

- `search_documents(query, strategy, filters, top_k)` runs the staged pipeline from
  [ARCHITECTURE.md](ARCHITECTURE.md) section 5.4.
- **Corrective RAG:** each chunk is graded relevant, partial or irrelevant. If too few pass, the tool returns the
  grades and a suggestion (rephrase, split, switch to keywords), and the agent decides.
- At most 3 retrieval rounds. After that it reports what is missing.
- Web search is **not** an automatic fallback. The knowledge agent reports a gap, and the supervisor may create a
  research task. Your documents and the open web stay clearly separate.

### 3.3 Coding agent

- Sources: uploaded files, or a public GitHub repository.
- Repositories are downloaded as an archive and unpacked **in memory**. Limits: 25 MB, 2,000 files, 500 KB per
  file. Binaries, lock files, `node_modules`, symlinks and unsafe paths are skipped.
- Lexical search is regex with a time limit. Semantic search uses code-aware chunks, split on functions and classes
  where the language is supported.
- Every reference is `path:start-end`, and code checks that the lines exist and match the quote.
- **Code is never executed.**

### 3.4 Research agent

- Works through a `SearchProvider` interface, with Tavily first.
- With no key, the tool is not registered and the planner is told so. It never returns invented results.
- Validation: at least two independent domains for a key claim, or the claim is marked "single source". Dates are
  kept, and duplicates of the same article count once.
- It works from search result text and does not open arbitrary pages.

### 3.5 Critic

1. **Code first:** every claim has evidence, every evidence ID exists, quotes match their source.
2. **Then the model:** does the evidence support the claim, do findings conflict, is anything asked still
   unanswered?

If evidence is insufficient and a round is left, its follow-ups become new tasks. After 2 rounds the answer goes
out marked **partial**, listing the gaps.

---

## 4. Routing

Routing functions are plain Python over state. The model proposes, code decides. Each decision emits a `routing`
event with a reason code.

| Decision | Rule |
|---|---|
| Direct or delegate | `plan.mode`, after validation |
| More work ready | A pending task has all its dependencies done |
| Dependency failed | Dependent tasks become `skipped`, with the reason |
| Critic loop | `insufficient`, rounds left, budget left, and at least one new follow-up |
| Stop early | Cancelled, or a limit reached: go to `synthesize` with what exists |

---

## 5. Parallel execution and isolation

Two agents run through `Send` streamed interleaved events, each under its own namespace **[probed]**.

- A specialist gets a `TaskBrief` and any listed inputs. It does **not** get the chat, other agents' messages, or
  the overall plan.
- Each has its own window, budget, tool set and scratchpad area.
- Shared per-session objects (event log, scratchpad, store, indexes) use locks. Index rebuilds create a new index
  and swap it in, so searches never see a half-built one.
- The number of parallel calls is capped to stay within provider rate limits.

---

## 6. Human approval

Uses `HumanInTheLoopMiddleware` with `interrupt_mode="per_call"`, and `interrupt()` in the memory node.

| Action | Default |
|---|---|
| Load a GitHub repository | Ask |
| Web search | Ask once per run (can be set to always or never) |
| Save an instruction to procedural memory | Ask |
| Go past the token limit | Ask |
| Search uploaded documents | Never ask |

The chat page shows the action, its arguments, and Approve, Edit or Reject. A rejected call returns a message to the
agent, which carries on without it.

**Rules**
- Several agents can pause at once. Answers are matched by interrupt ID and resumed together **[probed]**.
- A resumed step runs again from its start, so nothing with side effects may come before the pause.
- `interrupt()` works by raising an exception. Our error handling must never catch it, so agent wrappers catch
  specific errors only. A test covers this.
- A paused run survives moving between pages, but not an app restart.

---

## 7. Limits and failures

| Limit | Default | On reaching it |
|---|---|---|
| Steps per specialist | 8 model calls | Partial finding |
| Tool calls per specialist | 12 | Partial finding |
| Retrieval rounds | 3 | Partial finding |
| Critic rounds | 2 | Partial answer |
| Tasks per plan | 5, plus follow-ups | Extra tasks dropped, with an event |
| Parallel specialists | 3 | Others wait |
| Tokens per run | 150,000 | Ask, or finish with what exists |
| Time per run | 180 s | Finish with what exists |
| LangGraph `recursion_limit` | 60 | Safety net; should never be reached |

The recursion limit raises an error when hit **[probed]**, so our own softer limits must act first.

**Time limits.** LangGraph's node timeouts work only on async nodes **[docs]**, and this app uses sync nodes in a
worker thread. So the run deadline is checked between steps, and each provider call has its own client timeout.

| Failure | Response |
|---|---|
| Rate limit or network error | Up to 3 attempts with growing delay; each shown |
| Bad key or bad request | No retry; a clear message without the key |
| Tool error | Returned to the agent as an error result it can react to |
| Invalid structured output | One repair, then that call's fallback |
| Specialist fails | `Finding(status="failed")`; the others continue |
| Everything fails | The answer says so. Nothing is invented. |

---

## 8. What the Agent Graph page shows

- **Layout** comes from the compiled graph itself, so the picture cannot drift from the code.
- **State** comes from events: idle, running, waiting for approval, done, failed. Repeats show a counter.
- Clicking a node shows its task, routing reasons, tool calls, attempts, tokens and a link to its context.
- A finished run can be replayed step by step from its stored events, and is labelled as a replay.

---

## 9. Trade-offs

| Decision | Benefit | Cost |
|---|---|---|
| Fixed supervisor graph | Testable, visible, bounded | Less flexible than a free agent |
| Findings only, not transcripts | Small, clean contexts | Detail can be lost; scratchpad references help |
| Critic as a node | Predictable cost | Cannot investigate by itself |
| Sync nodes in a thread | Simpler with Streamlit | No built-in node timeouts |
| Multi-agent at all | Shows isolation and parallel work | More tokens and time than one agent for simple questions; the `direct` route and Evaluation Lab show this |
