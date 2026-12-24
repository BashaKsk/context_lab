# ContextLab: Context Engineering

Status: **proposal, waiting for approval.** **[probed]** and **[docs]** are explained in
[ARCHITECTURE.md](ARCHITECTURE.md).

---

## 1. The core idea: a ledger and projections

- The **ledger** is the agent's message list in LangGraph state. It only grows. No operation edits it.
- A **projection** is what one model call receives. The pipeline builds it fresh from the ledger each time.

LangChain supports this directly: a `wrap_model_call` hook can pass an altered request to the model without
changing saved state. In a probe the model saw the edited message while state kept the original **[probed]**.

Why not use the built-in `SummarizationMiddleware`? It deletes messages from state and replaces them with a
summary. That is sensible in production, but then "before" no longer exists, and showing before and after is
the point of this app. The Evaluation Lab can include it as a comparison.

---

## 2. Context as blocks

Operations work on typed blocks, not raw messages.

```python
class ContextBlock(BaseModel):
    id: str
    category: ContextCategory        # the seven categories in EVENT_SCHEMA.md
    content: str
    tokens: TokenCount
    trust: Literal["system", "user", "derived", "untrusted"]
    origin: BlockOrigin              # message ID, chunk ID, tool call ID or memory ID
    group_id: str | None             # blocks that must stay together
    pinned: bool = False             # never removed
    relevance: float | None = None
    turn: int
    parents: list[str] = []          # what this was made from
    scratch_ref: str | None = None

class ContextWindow(BaseModel):
    blocks: list[ContextBlock]
    budget: TokenBudget
```

**Always pinned:** system instructions, the current user message, the task brief, and the newest tool result.
**Grouped:** a tool call and its result. Providers reject one without the other, so they live or die together.

---

## 3. The pipeline

```mermaid
flowchart TB
  L[Ledger, tools, memories] --> A[1 Assemble blocks]
  A --> B[2 Quarantine untrusted instructions]
  B --> C[3 Deduplicate]
  C --> D[4 Filter by relevance and prune stale]
  D --> E[5 Check for conflicts]
  E --> F[6 Extract passages from long documents]
  F --> G[7 Offload large tool outputs]
  G --> H{Over budget?}
  H -- no --> K
  H -- yes --> I[8 Compact older history]
  I --> J{Still over?}
  J -- yes --> T[9 Truncate, last resort]
  J -- no --> K
  T --> K[10 Render and check invariants]
  K --> S[Snapshot] --> M[Model call]
```

**Why this order**
- Safety first, so quarantined text is never summarised into something that looks trusted.
- Free and lossless steps before steps that lose information or cost a model call.
- Compaction runs only when needed.
- Truncation is last, because it is the bluntest tool.

Isolation, memory retrieval and tool selection happen once per task, before this loop (section 5).
Restoration happens when an agent asks for it (section 4.8).

Each step can be switched off. With everything off, the pipeline passes the ledger through unchanged, which is
the "context engineering disabled" arm in the Evaluation Lab.

### 3.1 Token budget

```python
class TokenBudget(BaseModel):
    window: int                  # model's context size
    working_limit: int           # what we allow ourselves; default 16,000
    reserve_output: int          # default 2,000
    shares: dict[ContextCategory, float]
```

Current Claude models accept 1,000,000 tokens **[probed, model profile]**, so real questions would never reach
the limit and nothing would happen on screen. The app uses a smaller **working limit**, adjustable from 4,000
upward, and says clearly that this is a teaching limit and not the model's.

Default shares of the input: system 10%, tools 10%, memories 10%, history 25%, retrieved 30%, tool outputs 15%.
A category may borrow unused space from another. Shares decide *what to cut first*, not hard walls.

---

## 4. Operations

**Lossless** means the model can still get everything. **Lossy** means something is gone from the window.
**Recoverable** means the original is kept in the scratchpad.

| # | Operation | Fidelity | Recoverable | Model call |
|---|---|---|---|---|
| 4.1 | Deduplication, exact | Lossless | yes | no |
| 4.1 | Deduplication, near-duplicate | Lossy | yes | no |
| 4.2 | Pruning | Lossy | yes | no |
| 4.3 | Extraction | Lossy | yes | optional |
| 4.4 | Truncation | Lossy | yes | no |
| 4.5 | Compaction | Lossy | yes | yes |
| 4.6 | Summarisation | Lossy | yes | yes |
| 4.7 | Scratchpad offloading | Lossless | yes | no |
| 4.8 | Restoration | Lossless | n/a | no |
| 4.9 | Isolation | Lossless | n/a | no |
| 4.10 | Token budgeting | Decides only | n/a | no |

**4.1 Deduplication.** Exact: same hash after normalising spaces and case. Near: cosine similarity of 0.95 or
more *and* high word overlap, so two chunks that differ by one number are not merged. The survivor keeps every
source citation.

**4.2 Pruning.** Removes blocks that are irrelevant (score under a threshold) or stale (an older result of the
same tool with the same arguments). Pinned blocks are exempt. At least two evidence blocks always remain.

**4.3 Extraction.** For a long block, keep the sentences most similar to the task, plus one neighbour each side.
Output is always verbatim text with character positions, so highlighting is exact and nothing is paraphrased.

**4.4 Truncation.** Cuts at a sentence boundary, keeps the start and end, and leaves a marker with the reference
to the full text. Never applied to system instructions or the user's question.

**4.5 Compaction.** Replaces a run of older turns with one structured record:

```python
class CompactionRecord(BaseModel):
    id: str; covers: list[str]           # message IDs
    goal: str; decisions: list[str]; facts: list[SourcedFact]
    open_items: list[str]; scratch_refs: list[str]
```

The record is saved in agent state and reused, so it is not paid for again on every call. New turns extend it.
If the record is not smaller than what it replaces, the result is discarded and reported as `skipped`.

**4.6 Summarisation.** Shrinks *one* long item. Compaction merges *many*. They are separate components with
separate pictures.

**4.7 Scratchpad offloading.** A tool output over 1,500 tokens moves to the scratchpad. The window keeps a stub:
reference ID, tool name, size, and a short preview of the first lines.

**4.8 Restoration.** Two tools let an agent bring data back: `read_scratchpad(ref, query=None, offset=0)` and
`list_scratchpad()`. Restored text is pinned for the current task, so the next step does not offload it again.
Reads are paged, so restoring cannot overflow the window.

**4.9 Isolation.** Each specialist receives only its task brief and its own tools, never the full chat or other
agents' notes. The event shows the separate windows and what each one did *not* receive.

### 4.11 Scratchpad

A plain dictionary per session, as the spec asks:

```python
class ScratchEntry(BaseModel):
    ref: str                    # "sp://<task>/<short hash>"
    content: str; tokens: TokenCount
    trust: str                  # carried over; untrusted stays untrusted
    origin: BlockOrigin; created_by: str; created_at: datetime
    reads: int = 0
```

An agent can read references from its own task, and references the supervisor gave it. Other references return
"not found".

### 4.12 Invariants, checked after every operation

1. Every input block is accounted for exactly once.
2. Pinned blocks are unchanged.
3. Every tool call still has its result, and the other way round.
4. Trust never rises. A summary of untrusted text is still untrusted.
5. Every scratchpad reference in the window can be opened.
6. Message order is valid for the provider.
7. If anything before a reasoning block changed, that block and later ones are removed
   ([ARCHITECTURE.md](ARCHITECTURE.md) section 6.2).

If an invariant fails, the pipeline uses the last valid window and emits a `failed` event. A bug in one
operation should not end the run.

---

## 5. Middleware lifecycle

### 5.1 The hooks

| Hook | Runs | Can change |
|---|---|---|
| `before_agent` | Once, at the start | State |
| `before_model` | Before each model call | State; can end the loop |
| `wrap_model_call` | Around each model call | The request, without touching state |
| `after_model` | After each reply | State; can jump to another step |
| `wrap_tool_call` | Around each tool call | Arguments, result, or skip the call |
| `after_agent` | Once, at the end | State |

Order for `[A, B]`, confirmed in a probe **[probed]**:
`A.before → B.before → A.wrap → B.wrap → model → B.wrap ends → A.wrap ends → B.after → A.after`.
The first middleware in the list is the outermost.

### 5.2 Our stack

| Position | Middleware | Hooks used | Job |
|---|---|---|---|
| 1 (outermost) | `HumanInTheLoopMiddleware` (built in, per-call mode) | `wrap_tool_call` | Approval before sensitive tools start |
| 2 | `RunGuard` | `before_model`, `wrap_tool_call` | Cancel, time and token limits, repeated-call detection |
| 3 | `MemoryAndTools` | `before_agent`, `wrap_model_call` | Retrieve memories once, choose tools once, apply the choice |
| 4 | `ContextPipeline` | `wrap_model_call` | Section 3 |
| 5 | `ModelRetryMiddleware` (built in) | `wrap_model_call` | Retries, inside the pipeline so a retry does not repeat the pipeline |
| 6 (innermost) | `Capture` | `wrap_model_call` | Snapshot of the final request, usage, latency |
| Tools | `ToolRetryMiddleware` (built in), `ToolOutput` | `wrap_tool_call` | Retry safe tools; label output as untrusted; events |

The approval middleware must be outermost. In per-call mode it pauses inside the tool step, and that step starts
over on resume. In a probe, middleware placed outside it ran its tool hook twice, while middleware inside it ran
once **[probed]**. Outermost, it cannot make our counters or events repeat.

`Capture` must be the innermost model hook. Then the inspector shows exactly what was handed to the provider adapter, after
every other change. (The adapter's own formatting comes after that, and is not shown.)

```mermaid
sequenceDiagram
  participant S as State (ledger)
  participant G as RunGuard
  participant T as MemoryAndTools
  participant P as ContextPipeline
  participant C as Capture
  participant M as Model
  participant H as Approval
  participant X as Tool
  Note over T: before_agent: memories and tools chosen once
  loop each step
    G->>G: before_model: limits, cancel
    S->>T: request
    T->>P: selected tools only
    P->>P: operations, events
    P->>C: projection
    C->>C: snapshot
    C->>M: call
    M-->>S: reply added to ledger
    S->>H: tool call
    H->>H: pause if approval needed
    H->>X: run tool
    X-->>S: full result added to ledger
  end
```

### 5.3 Why one pipeline middleware instead of ten

The operations depend on one shared budget and must run in a fixed order. As separate middleware, the order
would be hidden in a list, and each one would recount tokens. Operations stay independent classes with their
own tests; one middleware runs them.

### 5.4 Saving state from the pipeline

A `wrap_model_call` hook may return `ExtendedModelResponse` with a `Command` to update state **[docs]**. We use
it only to save new `CompactionRecord`s, never to change messages.

---

## 6. Context retrieval and tool selection

**Tool registry.** One central `ToolRegistry`. Each `ToolSpec` has a name, a detailed description (what it does,
when to use it, when *not* to, example inputs), category, risk level (`read`, `external`, `write`), whether it
needs approval, whether retry is safe, and which agents may use it.

**Selection** happens once per task, in this order:
1. Keep tools this agent is allowed to use.
2. Drop tools that cannot work now (no web key, no documents loaded).
3. Rank the rest by BM25 plus embedding similarity between the task and the tool description.
4. Keep the top 5, plus always-on tools such as `read_scratchpad`.

The chosen set is then **frozen for the task**. Changing tools mid-task would break prompt caching and
invalidate reasoning blocks. An agent that needs more can call `find_tools(query)`; the additions are recorded
as a new selection event.

All tools are registered with the agent so they can run, but the model only sees the chosen ones. If a model
calls a tool that was not offered, the call is refused and counted as a confusion signal.

**Search strategy selection** (dense, sparse, hybrid; decompose or not) is a small structured decision with a
short reason code, shown as a `routing` event.

---

## 7. Failure modes

These are **signals, not proof**. Each check reports what it measured, and the UI says "possible".

| Failure | Meaning | Signals measured | Response |
|---|---|---|---|
| **Rot** | Quality drops as the window fills | Window use above 80%; share of tokens in low-relevance blocks above 50%; many old turns | Prune, then compact; move key evidence near the question |
| **Poisoning** | False or hostile content is treated as true | Instruction-like patterns in untrusted text; optional model check; facts with no source | Quarantine the block; block it from memory |
| **Clash** | Sources disagree | Similar blocks, then a model check for contradiction on the top pairs | Keep both, label source and date, tell the answer step to report the disagreement |
| **Confusion** | Too much irrelevant material leads to wrong choices | Many tools offered; near-identical tool descriptions; calls to unknown tools or with bad arguments | Tighter tool selection, stricter relevance filter |
| **Distraction** | The agent repeats history instead of solving the task | Same tool with same arguments twice; history above 50% of the window; no new evidence in two steps | Refuse the repeat, compact history, restate the task |

Thresholds are starting points and will be tuned in Phase 7.

### 7.1 Untrusted content

Detection will miss some attacks, so the design does not depend on it:

1. **Placement.** Retrieved text and tool output never go in the system message.
2. **Marking.** They are wrapped in tags with a random per-run ID, and any copy of that tag inside the text is
   escaped. The system prompt says content in the tags is data.
3. **No authority.** Routing, tool permissions, limits and approvals are decided in code. Text cannot change them.
4. **Small blast radius.** No tool can send messages, run code or fetch any URL it likes. Search and GitHub
   fetches can require approval.
5. **Memory gate.** Untrusted content can never become procedural memory (section 8.3).
6. **Pattern checks** then quarantine obvious cases, and the user can see and release what was held back.

The test set contains planted attacks. We report the measured result, not a claim of being injection-proof.

---

## 8. Memory

### 8.1 Four kinds

| Kind | Holds | Where | Example |
|---|---|---|---|
| Short-term | This conversation | Graph state, `InMemorySaver` | Last few turns |
| Semantic | Facts | `InMemoryStore`, `(session, "semantic")` | "The user's project uses Python 3.12" |
| Episodic | What happened before | `(session, "episodic")` | "Comparing two PDFs worked with decomposition" |
| Procedural | How to behave | `(session, "procedural")` | "Answer in bullet points" |

All of it disappears when the app restarts, and none of it is shared between sessions.

```python
class MemoryRecord(BaseModel):
    id: str; kind: Literal["semantic", "episodic", "procedural"]
    text: str
    source: MemorySource                 # run ID, message or chunk ID, trust
    confidence: float; importance: float
    created_at: datetime; updated_at: datetime
    last_used_at: datetime | None; uses: int = 0
    supersedes: str | None = None; active: bool = True
```

### 8.2 Retrieval

`score = 0.6 × similarity + 0.2 × recency + 0.2 × importance`, minimum similarity 0.35, top 5, within the memory
share of the budget. The store does the vector search (confirmed to stay inside the namespace **[probed]**); we
compute the final score and show its parts.

### 8.3 Writing

After an answer, the memory manager (a graph node, not an agent):

1. **Extracts** candidates with one structured utility call.
2. **Gates** them. Procedural memory comes only from what the user said, and needs approval by default. Facts
   from documents are saved as "document X says…", with the source.
3. **Compares** each with existing records: a near-duplicate updates the old one, a contradiction replaces it
   (the old one is kept as inactive), anything else is added.
4. **Emits** an event for each action, including rejections.

---

## 9. Cost of context engineering

Compaction, summarisation, conflict checks and memory extraction call the utility model. The app shows that cost
beside the tokens saved. For short conversations, context engineering is expected to cost more than it saves,
and the Evaluation Lab should show that honestly.

Changing earlier context also resets the provider's prompt cache, so fewer tokens does not always mean a lower
bill. Where the provider reports cached tokens, the UI shows them.

---

## 10. Limitations

- Relevance comes from small embedding models. It can prune something important; that is why originals are kept.
- Summaries can drop or distort facts. Compaction keeps source IDs so facts can be checked.
- Conflict detection looks only at the most similar pairs, so it misses some.
- Category token counts are estimates.
- The inspector shows what our code sent to the provider adapter, not how the provider formats it internally.
