# ContextLab: Event Schema

Status: **proposal, waiting for approval.** **[probed]** and **[docs]** are explained in
[ARCHITECTURE.md](ARCHITECTURE.md).

Events are the contract between the engine and the screen. The UI may only draw what an event says, and an
event may only say what the engine measured.

---

## 1. How an event travels

```mermaid
flowchart LR
  OP[Operation runs] --> RUN[EventEmitter<br/>measures and builds event]
  OP --> SNAP[SnapshotStore<br/>redacts, keeps full text]
  RUN --> W[stream writer]
  W --> ST["graph.stream(version='v2',<br/>subgraphs=True)"]
  ST --> RM[RunManager worker]
  RM --> LOG[EventLog<br/>redacts, assigns seq]
  LOG --> F[Streamlit fragment polls after last seq]
```

The runner requests these stream modes in one call: `custom`, `messages`, `tools`, `updates`, `checkpoints`.

| Mode | Becomes |
|---|---|
| `custom` | Our own events, unchanged |
| `messages` | Answer text as it streams, and usage metadata |
| `tools` | Tool started, finished, failed |
| `updates` | Node completion and interrupts |
| `checkpoints` | A `checkpoint` event each time LangGraph saves the chat (short-term memory) |

Each part has `type`, `ns` and `data`. `ns` is a tuple naming the subgraph, for example
`('work:895634cc-…',)`, which is how events from agents running in parallel are told apart **[probed]**.

---

## 2. Rules that keep events honest

1. **Operations cannot report on themselves.** An operation returns a new context window. The shared
   `OperationRunner` compares input with output, counts tokens, times it and builds the event.
2. **The books must balance.** Every input block ends up in exactly one of: retained, removed, offloaded or
   transformed. A mismatch raises an error in tests and emits a `failed` event in the app.
3. **No change is reported as no change.** An operation that ran and did nothing emits `skipped` with a reason.
4. **Every count says how it was obtained** (section 5).
5. **Explanations come from templates filled with measured values**, not from a model. Example:
   "Removed 3 of 9 chunks scoring below 0.35."
6. **No private reasoning.** Model reasoning blocks are never stored or shown. The UI shows actions and
   short decision summaries.

---

## 3. Models

### 3.1 Shared envelope

```python
class EventBase(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    schema_version: Literal[1] = 1
    event_id: str                    # uuid4
    seq: int | None = None           # assigned by EventLog; gives the final order
    timestamp: datetime              # UTC
    run_id: str
    session_id: str
    agent_name: str                  # "supervisor", "knowledge", ...
    task_id: str | None = None
    namespace: tuple[str, ...] = ()
    span_id: str                     # joins the started and finished events
    parent_span_id: str | None = None
    status: Literal["started", "completed", "failed", "skipped", "cancelled"]
    duration_ms: float | None = None # monotonic clock; None while started
    dedupe_key: str                  # see section 4
    replayed: bool = False
```

### 3.2 Context operation event (the important one)

```python
class PatternName(StrEnum):
    DEDUPLICATION = "deduplication"
    PRUNING = "pruning"
    EXTRACTION = "extraction"
    TRUNCATION = "truncation"
    COMPACTION = "compaction"
    SUMMARIZATION = "summarization"
    OFFLOADING = "scratchpad_offloading"
    RESTORATION = "context_restoration"
    ISOLATION = "context_isolation"
    TOOL_SELECTION = "dynamic_tool_selection"
    RELEVANCE_FILTER = "relevance_filter"
    MEMORY_RETRIEVAL = "memory_retrieval"
    MEMORY_WRITE = "memory_write"
    BUDGETING = "token_budgeting"
    QUARANTINE = "quarantine"
    FAILURE_CHECK = "failure_check"

class ContextOperationEvent(EventBase):
    kind: Literal["context_operation"] = "context_operation"
    pattern: PatternName
    fidelity: Literal["lossless", "lossy"]
    recoverable: bool                # originals are in the scratchpad
    input_context: ContextView
    output_context: ContextView
    tokens_before: TokenCount
    tokens_after: TokenCount
    removed: list[ItemChange] = []
    retained: list[str] = []         # block IDs
    offloaded: list[ItemChange] = []
    transformed: list[Transformation] = []
    scratchpad_refs: list[str] = []
    model_usage: Usage | None = None # when the operation itself called a model
    explanation: str
```

### 3.3 Supporting types

```python
class ContextCategory(StrEnum):
    SYSTEM = "system_instructions"
    USER = "user_messages"
    HISTORY = "conversation_history"
    TOOL_DEFINITIONS = "tool_definitions"
    TOOL_OUTPUTS = "tool_outputs"
    RETRIEVED = "retrieved_documents"
    MEMORIES = "memories"

class BlockRef(BaseModel):
    block_id: str
    category: ContextCategory
    label: str                       # "report.pdf p.4"
    preview: str                     # redacted, at most 200 characters
    tokens: TokenCount
    trust: Literal["system", "user", "derived", "untrusted"]

class ContextView(BaseModel):
    snapshot_id: str                 # full redacted text is in SnapshotStore
    blocks: list[BlockRef]
    totals: list[CategoryTokens]

class ItemChange(BaseModel):
    block_id: str
    reason: ReasonCode               # duplicate, stale, low_relevance, over_budget, injection, ...
    score: float | None = None
    detail: str | None = None

class Transformation(BaseModel):
    source_ids: list[str]            # many sources to one result shows a merge
    result_id: str
    spans: list[TextSpan] = []       # kept passages, for highlighting

class TokenCount(BaseModel):
    value: int
    method: Literal["provider_usage", "provider_count_api", "approximate"]
```

Events hold **previews**, and full text lives once in the `SnapshotStore`. Without that split, a long run
would copy the whole context into every event.

### 3.4 Other events

| `kind` | Main fields | Emitted by |
|---|---|---|
| `run` | question, profile, final status, totals | RunManager |
| `agent` | task brief, step count | Supervisor and agent wrappers |
| `plan` | tasks and dependencies | Supervisor |
| `routing` | from, to, reason code, inputs to the decision | Conditional edges |
| `model_call` | model, role, snapshot ID, usage, latency, attempt, retries | Capture middleware |
| `tool_call` | tool, redacted arguments, output size, attempt, error | Tool middleware |
| `retrieval` | stage, queries, candidates in and out, per-stage scores, index in use | RAG stages |
| `memory` | memory kind, action, record IDs, scores | Memory service |
| `critique` | verdicts per claim, conflicts, follow-up tasks | Critic |
| `approval` | interrupt ID, request, decision | Approval step |
| `budget` | limit, used, action taken | Run guard |
| `checkpoint` | number of messages saved | RunManager |

All events form one Pydantic discriminated union on `kind`. Unknown kinds fail validation in tests.

---

## 4. Ordering, retries and resuming

- **Order.** Parallel agents finish in any order. `EventLog.append` takes a lock and assigns `seq`; that is the
  only order the UI uses. Timestamps are for display and duration.
- **Retries.** Each attempt is its own event with `attempt = n`. A node that fails twice and then succeeds
  shows three attempts. LangGraph reports the attempt number to the node **[probed]**.
- **Resume after approval.** When a paused step resumes, LangGraph runs that step again from its start. In the
  probe, events sent just before the pause were sent twice **[probed]**. Two protections:
  1. Approvals use the built-in human-in-the-loop middleware as the **outermost** middleware, so it pauses before
     any of our tool hooks or the tool itself runs. With that order, nothing repeated in the probe **[probed]**.
  2. Every event has a `dedupe_key` (run, namespace, step, tool call or model call number, pattern, status,
     attempt). A repeat is stored with `replayed=True` and hidden from charts and totals.

---

## 5. Token accounting

| Method | Source | Shown as |
|---|---|---|
| `provider_usage` | `usage_metadata` on the model's reply | Plain number |
| `provider_count_api` | Provider's counting endpoint, optional | Plain number |
| `approximate` | Our own `estimate_tokens`: 4 characters per token, rounded up | Number with `~` and "estimate" |

- **Total input tokens** for a finished call are exact when the provider reports usage.
- **The split by category is always an estimate**, because providers report only a total. After the call, the
  estimates are scaled so they add up to the exact total, and the chart says "total exact, split estimated".
- **Before a call**, all numbers are estimates.
- Operations compare before and after with the **same** method, so savings are like for like.
- Tokens spent *by* context engineering (a compaction call, for example) are tracked in `model_usage` and shown
  as a cost next to the savings. An operation that costs more than it saves will look that way.
- `tiktoken` is not used for Claude, because it is a different tokenizer and undercounts.

---

## 6. Redaction

Redaction runs **before** anything is stored, so secrets never reach the log or the inspector.

| Matched | Shown as |
|---|---|
| Values of our own configured secrets (exact match) | `[REDACTED:configured_secret]` |
| Common key formats, bearer tokens, private key blocks, passwords in URLs | `[REDACTED:credential]` |
| Email, phone, card numbers (Luhn-checked) | `[REDACTED:pii]`, can be switched off |

Redaction affects the **display copy only**. The model still receives the original text unless
"redact before sending" is on. The inspector says which applies. Pattern matching will miss some secrets.

---

## 7. From event to picture

Each pattern has its own renderer in `src/ui/visualizations/`, taking one event and returning a figure or
component. Renderers do no calculation beyond layout.

| Pattern | Picture | Fields used |
|---|---|---|
| Deduplication | Many cards joined by lines into one | `transformed.source_ids`, `result_id` |
| Pruning | Grid of blocks; removed ones greyed with the reason | `removed`, `retained` |
| Extraction | Source text with kept passages highlighted | `transformed.spans` |
| Truncation | Bar cut at the limit, cut part hatched | `tokens_before`, `tokens_after` |
| Compaction, summarisation | Stack of messages shrinking to one card, with ratio | `transformed`, tokens, `model_usage` |
| Offloading | Two columns, window and scratchpad, with the reference ID left behind | `offloaded`, `scratchpad_refs` |
| Restoration | The same two columns, reversed | `scratchpad_refs`, `output_context` |
| Isolation | One separate window per agent, side by side | `namespace`, `output_context` |
| Tool selection | Full registry as chips, chosen ones filled, with scores | `retained`, `removed` |
| Memory retrieval | Memory cards moving into the window, with scores | `memory` event, `output_context` |
| Memory writing | Facts, experiences and instructions in three lanes | `memory` event |
| Quarantine | Block behind a warning border, matched rule shown | `removed.reason` |

**Live context window:** one stacked bar per model call, in the seven categories, with a line at the budget.
It is drawn from the `model_call` snapshot, so it shows what was really sent.

---

## 8. Example

Illustrative values, shown only to document the format.

```json
{
  "kind": "context_operation",
  "schema_version": 1,
  "event_id": "0d2f…", "seq": 42,
  "timestamp": "2027-01-05T10:15:02.114Z",
  "run_id": "run_7c", "session_id": "ses_a1",
  "agent_name": "knowledge", "task_id": "t1",
  "namespace": ["knowledge:895634cc"],
  "span_id": "sp_19", "status": "completed", "duration_ms": 3.8,
  "dedupe_key": "run_7c|knowledge:895634cc|model:2|scratchpad_offloading|completed|1",
  "pattern": "scratchpad_offloading",
  "fidelity": "lossless", "recoverable": true,
  "tokens_before": {"value": 9120, "method": "approximate"},
  "tokens_after": {"value": 2310, "method": "approximate"},
  "offloaded": [{"block_id": "b_31", "reason": "over_inline_limit"}],
  "retained": ["b_01", "b_02", "b_30"],
  "scratchpad_refs": ["sp://t1/3f9a"],
  "explanation": "Moved 1 tool output (6,900 tokens) to the scratchpad; limit is 1,500."
}
```

(`input_context` and `output_context` are left out here for length.)

---

## 9. Schema tests

- Each event kind survives a JSON round trip.
- Randomised tests run every operation on random windows and check that the books balance.
- A secret placed in a document, tool output and memory never appears in the log or snapshots.
- 1,000 events from 8 threads get unique, gap-free `seq` values.
- Interrupt and resume does not change chart totals.
- Every `PatternName` has a renderer, and each renderer works on a recorded real event.
