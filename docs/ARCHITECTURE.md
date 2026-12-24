# ContextLab: Architecture

Status: **proposal, waiting for approval.** No implementation code exists yet.
Written 24 December 2026.

| Document | Covers |
|---|---|
| **ARCHITECTURE.md** (this file) | High-level design, low-level design, RAG engine, sessions, providers, dependencies |
| [CONTEXT_ENGINEERING.md](CONTEXT_ENGINEERING.md) | The context pipeline, each operation, middleware lifecycle, failure modes, memory |
| [AGENT_ORCHESTRATION.md](AGENT_ORCHESTRATION.md) | Graphs, state schemas, agents, approvals, limits |
| [EVENT_SCHEMA.md](EVENT_SCHEMA.md) | Event models, streaming path, token accounting, redaction, visual mapping |
| [IMPLEMENTATION_PLAN.md](IMPLEMENTATION_PLAN.md) | Phases, tests, acceptance criteria, risks, decisions needed |

Facts marked **[probed]** were checked on 24 December 2026 by running a short script against the exact
package versions in section 9, on Python 3.12.11 on this Mac, using a fake chat model. Facts marked
**[docs]** come from the current LangChain, LangGraph, Streamlit or Anthropic documentation. Everything
else is a design choice.

---

## 1. What we are building

A Streamlit app where someone uploads documents, asks a question, and watches how the context given to
each model call is assembled, cut down, moved out and restored while agents work on the answer.

The product is the **visible context engineering**. The chat is how you trigger it.

Four principles follow, and the rest of the design serves them:

1. **Nothing on screen is invented.** Every picture is drawn from an event produced by code that really ran.
2. **The original is never edited.** The conversation is an append-only ledger. Each model call gets a
   *projection* of it, so before and after can always be compared.
3. **Every technique is a switch.** RAG and context features are strategies the user can turn on or off.
4. **One session cannot see another.** State lives in per-session objects, not in shared globals.

---

## 2. High-level design

```mermaid
flowchart TB
  subgraph UI["Streamlit UI (script thread)"]
    P1[Chat Playground]
    P2[Knowledge Base]
    P3[Context Inspector]
    P4[Agent Graph]
    P5[Memory Inspector]
    P6[Evaluation Lab]
  end

  subgraph SESSION["SessionContext (one per browser session)"]
    RM[RunManager<br/>worker thread]
    EL[EventLog<br/>append-only]
    SS[SnapshotStore]
    SP[Scratchpad<br/>dict]
    KB[KnowledgeBase<br/>chunks, FAISS, BM25]
    MEM[InMemoryStore]
    CP[InMemorySaver]
  end

  subgraph CORE["Orchestration (worker thread)"]
    SG[Supervisor graph]
    AG[Specialist agents<br/>create_agent]
    MW[Middleware stack]
    CE[Context pipeline]
  end

  subgraph SHARED["Process-wide, read-only"]
    EMB[Embedding model]
    CE2[Cross-encoder]
    CFG[Settings]
  end

  EXT[LLM provider / Tavily / GitHub]

  P1 -->|start, cancel, approve| RM
  RM --> SG --> AG --> MW --> CE
  AG --> KB
  CE --> SP
  SG --> MEM
  SG --> CP
  MW -->|model call| EXT
  AG -->|tools| EXT
  CE -.events.-> RM
  RM -.append.-> EL
  CE -.snapshots.-> SS
  EL -.poll.-> UI
  SS -.on demand.-> P3
  KB --> SHARED
```

### 2.1 Layers and who may import whom

| Layer | Folders | May import |
|---|---|---|
| UI | `app.py`, `pages/`, `src/ui/` | everything below; nothing imports UI |
| Orchestration | `src/graphs/`, `src/agents/`, `src/middleware/` | domain, foundation |
| Domain | `src/rag/`, `src/context_engineering/`, `src/memory/`, `src/scratchpad/`, `src/tools/`, `src/evaluation/` | foundation |
| Foundation | `src/schemas/`, `src/events/`, `src/config/` | standard library, Pydantic, LangChain core types |

Only the UI layer may import `streamlit`. A test enforces it by scanning imports. That rule keeps every
engine testable without a browser.

### 2.2 One request, end to end

```mermaid
sequenceDiagram
  participant U as User
  participant UI as Workspace page
  participant RM as RunManager (worker)
  participant G as Supervisor graph
  participant A as Specialist agent
  participant P as Context pipeline
  participant M as LLM
  U->>UI: question
  UI->>RM: start(run)
  UI-->>UI: fragment polls EventLog
  RM->>G: graph.stream(version="v2", subgraphs=True)
  G->>G: load memory, plan
  G->>A: Send(TaskBrief) in parallel
  loop until the agent finishes
    A->>P: ledger + tools
    P->>P: run operations, emit events
    P->>M: final request (captured as a snapshot)
    M-->>A: tokens, usage
  end
  A-->>G: Finding + evidence
  G->>G: critic, synthesis, citation check, memory write
  RM-->>UI: all parts appended to EventLog
```

---

## 3. Why the graph runs in a worker thread

Streamlit reruns the whole script whenever a widget changes. If the graph ran inside the script, opening
the Context Inspector during a run would kill that run. So:

- `RunManager` starts one worker thread per run and iterates `graph.stream(...)` there.
- The worker only appends to a plain Python `EventLog`. It never calls a Streamlit command, because those
  commands need a session context that worker threads do not have **[docs]**.
- Pages show live data with `@st.fragment(run_every=0.4)`, which redraws only that part of the page.
  When no run is active the interval is `None`, so an idle page does no work.

A thread-to-fragment prototype behaved as expected, including a second session staying isolated **[probed]**.

**Trade-off:** updates arrive in steps of about 0.4 s, not token by token. That is enough for an operations
timeline. The interval is configurable.

**Rules**
- One active run per session. A second question while running is refused with a message.
- **Cancel** sets a flag checked before every model and tool call and between stream parts. A model call
  already in flight finishes first.
- After a cancel, the checkpoint keeps the last completed step **[probed]**.

---

## 4. Session isolation

`SessionContext` is created once per browser session and stored in `st.session_state`.

```python
@dataclass
class SessionContext:
    session_id: str            # uuid4
    events: EventLog
    snapshots: SnapshotStore
    scratchpad: Scratchpad
    knowledge: KnowledgeBase
    store: InMemoryStore       # long-term memory
    checkpointer: InMemorySaver
    runs: RunManager
    settings: SessionSettings  # strategy switches and limits
```

| Shared across sessions | Why it is safe |
|---|---|
| Embedding model, cross-encoder | Read-only weights, cached with `st.cache_resource` |
| `Settings` from the environment | Frozen after start-up |
| Compiled graph *factories* | Pure functions; the compiled graph itself is per session |

Each session gets **its own** store and checkpointer, not just its own key prefix in a shared one. Keys still
carry `session_id` as a second safeguard. Inside graphs, nodes reach the session through LangGraph's typed
runtime context, never through a global.

Per-session caps keep one session from using all memory (this Mac has 8 GB). Defaults: 50 MB of uploads,
5,000 chunks, 5,000 events, 200 snapshots, 20 MB of scratchpad. Oldest finished runs are evicted first, and
the UI says when it happens.

**Everything is lost when the app restarts.** That is what "in memory only" means, and the UI will say so.

---

## 5. RAG engine

### 5.1 Data model

```python
class SourceDocument(BaseModel):
    id: str; name: str; media_type: str; sha256: str
    pages: int | None; metadata: DocumentMetadata

class Chunk(BaseModel):
    id: str                    # stable hash of document + position + text
    document_id: str; text: str; ordinal: int
    page: int | None; heading_path: list[str]
    parent_id: str | None      # set for child chunks
    tokens: TokenCount; strategy: ChunkingStrategy

class RetrievedChunk(BaseModel):
    chunk: Chunk
    scores: list[StageScore]   # one per stage: dense, bm25, rrf, rerank, grade
    rank: int
```

`StageScore` keeps every stage's rank and score, so the UI can show *why* a chunk moved.

### 5.2 Ingestion and chunking

| Step | Approach |
|---|---|
| Parse | `pypdf` for PDF, Markdown with heading tracking, plain text. A PDF with no text layer is rejected with a clear message; there is no OCR. |
| Enrich | file name, page, heading path, hash, upload time, language guess |
| Fixed-size | token or character window with overlap |
| Recursive | `RecursiveCharacterTextSplitter` |
| Semantic | our own: split into sentences, embed 3-sentence windows, break at the 90th percentile of distance |
| Parent-child | small children indexed, larger parent returned, parents deduplicated |

Chunks longer than the embedding model's input limit are flagged in the preview, because the text past the
limit is silently ignored when embedding.

### 5.3 Vector indexes

We wrap FAISS directly, because we need control over index type, training and filtering. Vectors are
normalised and use inner product, so scores are cosine similarity.

| Index | Behaviour confirmed **[probed]** | How ContextLab handles it |
|---|---|---|
| FLAT | Exact; filtering works | Default |
| HNSW | Filtering works; **deleting is not implemented** | Removing a document rebuilds the index |
| IVFFlat | Fails if vectors < `nlist`; warns below 39 × `nlist`; adding before training fails | See below |

**IVFFlat rule.** `nlist = min(requested, count // 39)`. If that gives fewer than 4 lists (under 156 chunks),
the app builds FLAT instead and shows a notice saying which index is really in use and why.

**IVFFlat with filters.** A filtered search returned `-1` padding even when five matching vectors existed,
because the matches sat in lists that were not probed **[probed]**. Filtered IVF queries therefore probe all
lists, and `-1` results are always dropped.

### 5.4 Retrieval pipeline

```mermaid
flowchart LR
  Q[Query] --> PRE[Pre-retrieval<br/>rewrite, multi-query, HyDE, decompose]
  PRE --> D[Dense FAISS]
  PRE --> B[BM25]
  D --> F[RRF fusion]
  B --> F
  F --> R[Cross-encoder rerank]
  R --> G[Relevance grading]
  G --> K[Dynamic top-K]
  K --> C[Contextual compression]
  C --> E[Evidence set]
```

Every box is optional and implements one small interface:

```python
class RetrievalStage(Protocol):
    name: str
    def run(self, bundle: RetrievalBundle, ctx: StageContext) -> RetrievalBundle: ...
```

- **Hybrid search:** 20 candidates per side, fused with Reciprocal Rank Fusion, `k = 60`.
- **Metadata filters** are turned into FAISS ID selectors and applied to BM25 results too.
- **Dynamic top-K:** keep results until the score drops sharply or the token budget is reached. Minimum 2, maximum 12.
- **HyDE** text is used only to search. It never enters the answer context, because it is made up by the model.

### 5.5 Three profiles, also used by the Evaluation Lab

| Profile | Contents |
|---|---|
| **Vanilla** | Dense search, fixed top 4, one answer call |
| **Advanced** | Query rewrite, hybrid, RRF, rerank, dynamic top-K, compression |
| **Agentic** | The Knowledge agent decides whether to retrieve, how, and whether to try again ([AGENT_ORCHESTRATION.md](AGENT_ORCHESTRATION.md)) |

### 5.6 Citations

1. Evidence is given to the model with short IDs such as `[S3]`.
2. A **deterministic** check confirms each cited ID was really in the context of that call.
3. A **model-based** check asks whether the cited chunk supports the sentence.
4. Unsupported sentences are marked in the UI. They are not silently removed.

---

## 6. Models and providers

### 6.1 Roles

| Role | Used for |
|---|---|
| `main` | Planning, specialist agents, final answer |
| `utility` | Grading, query rewriting, extraction, compaction, memory extraction |
| `judge` | Evaluation only; should differ from `main` |
| `embedding`, `reranker` | Local ONNX models through `fastembed` |

```bash
# .env.example (created in Phase 1)
CONTEXTLAB_MAIN_MODEL=anthropic:claude-opus-5-6
CONTEXTLAB_UTILITY_MODEL=anthropic:claude-haiku-5-5
CONTEXTLAB_JUDGE_MODEL=anthropic:claude-sonnet-5-6
CONTEXTLAB_EMBEDDING_MODEL=BAAI/bge-small-en-v1.5
CONTEXTLAB_RERANKER_MODEL=Xenova/ms-marco-MiniLM-L-6-v2
ANTHROPIC_API_KEY=
# DeepSeek: set a model to deepseek:deepseek-flash
DEEPSEEK_API_KEY=
TAVILY_API_KEY=            # optional, enables web research
GITHUB_TOKEN=              # optional, raises the GitHub rate limit
LANGSMITH_TRACING=false    # when true, prompts and documents are sent to LangSmith
```

The defaults above are a proposal; the choice is decision 1 in the implementation plan.

### 6.2 Provider differences the code must hide

These sit in one place, `src/config/models.py`, as a `ProviderProfile`.

| Difference | Handling |
|---|---|
| DeepSeek rejects LangChain's default structured output mode (your course notes, tested October 2026) | Use `method="function_calling"` |
| Claude Opus 5.6 and Sonnet 5.6 reject forced tool calls and custom temperature **[docs]** | Use JSON-schema output; never send temperature |
| JSON-schema output can return empty free-form dictionaries **[docs]** | Our schemas use lists of typed items, not dictionaries |
| An OpenAI-compatible endpoint leaves streamed usage unset by default **[probed]** | Set `stream_usage=True`; if usage is still missing, label counts as estimates |
| New Claude models check that earlier history was not edited **[docs]** | See below |

**The history-edit rule matters most here.** On current Claude models, each reasoning block is tied to the
exact system prompt, tools and messages that came before it. If those change and the block is sent back, the
request can fail with a 400 error. ContextLab edits context on purpose, so the renderer must follow this rule:

> If any operation changed something earlier than a reasoning block, remove that reasoning block and all
> later ones from the request, and record that in the event.

Because every specialist starts a fresh conversation for each task, this only comes up inside long tool loops
and in multi-turn chat. The first live check of this rule is in Phase 3.

### 6.3 Structured output

Every structured call goes through one helper: validate with Pydantic, retry once with the validation error,
then use a documented fallback for that call (for example, "keep the chunk" when grading fails). The fallback
is visible as an event.

---

## 7. Security and privacy

| Risk | Control |
|---|---|
| Instructions hidden in documents, web pages, code or tool output | Treated as untrusted data; see [CONTEXT_ENGINEERING.md](CONTEXT_ENGINEERING.md) section 6 |
| Secrets shown in the inspector | Redaction runs before an event or snapshot is stored |
| Uploaded code | Read and searched only, **never executed** |
| GitHub archives | Downloaded to memory with size, file-count and path checks; public `github.com` only |
| Web research | Search through Tavily only; the app does not fetch arbitrary URLs |
| LangSmith | Off by default, because it sends prompts and documents to a third party |
| Rendering untrusted text | Never passed to `unsafe_allow_html`; HTML labels are escaped |

---

## 8. Low-level design: folder map

The layout follows section 9 of the spec. Files listed are the planned ones.

```
contextlab/
├── app.py                       # st.navigation, session bootstrap
├── pages/                       # workspace (the one main screen), and the detail pages it opens:
│                                # agent_graph, knowledge_base, context_inspector,
│                                # memory_inspector, timeline, evaluation_lab
├── src/
│   ├── config/                  # settings.py, models.py (ProviderProfile, build_model)
│   ├── schemas/                 # context.py, rag.py, agents.py, memory.py, evaluation.py
│   ├── events/                  # models.py, emitter.py, log.py, snapshots.py, redaction.py, tokens.py
│   ├── graphs/                  # supervisor.py, state.py, routing.py, runner.py (RunManager), session.py
│   ├── agents/                  # factory.py, knowledge.py, coding.py, research.py, critic.py, prompts.py
│   ├── middleware/              # run_guard.py, tool_selection.py, context_pipeline.py, capture.py, tool_output.py
│   ├── context_engineering/
│   │   ├── retrieval/           # tool_selector.py, relevance.py, search_strategy.py
│   │   ├── management/          # base.py, runner.py, planner.py, renderer.py, one file per operation
│   │   ├── storage/             # history projection, restoration
│   │   └── validation/          # rot.py, poisoning.py, clash.py, confusion.py, distraction.py, invariants.py
│   ├── memory/                  # service.py, extraction.py, scoring.py
│   ├── scratchpad/              # store.py
│   ├── tools/                   # registry.py, knowledge.py, code.py, web.py, scratchpad.py
│   ├── rag/                     # ingestion/ chunking/ indexing/ retrieval/ reranking/ profiles.py
│   ├── evaluation/              # datasets.py, metrics.py, judge.py, runner.py
│   └── ui/                      # components/ and visualizations/
├── tests/                       # unit/ graph/ ui/ live/ fakes/
└── docs/
```

`pages/` and `st.navigation` work together: when `st.navigation` is used, Streamlit's automatic page list is
off and our own titles and order apply **[probed]**.

**One screen, not many pages.** You asked for the whole agent lifecycle on a single page. So the workspace
shows the system map, chat, context window and timeline together, and the sidebar page list is hidden.
Clicking a box on the map, or "Open" on a panel, opens the detail page for it. A run keeps going meanwhile.

**The system map** is the high-level design drawn live. `src/ui/visualizations/system_map.py` works out each
box's state from recorded events only, so a box cannot light up unless that part really ran. Parts that are
not built yet are grey and name their phase: raise `BUILT_PHASE` and add the new event kinds as phases land.
It is drawn by a small Streamlit component (`system_map.js`, `system_map.css`) with real buttons, because
Plotly's click selection missed clicks when tested.

Code is imported as `from src.rag...`. The project runs in place (`streamlit run app.py`) and is not built as
an installable package.

### 8.1 Key interfaces

```python
class ContextOperation(Protocol):
    name: PatternName
    fidelity: Literal["lossless", "lossy"]
    def should_run(self, window: ContextWindow, ctx: OpContext) -> Decision: ...
    def apply(self, window: ContextWindow, ctx: OpContext) -> OpResult: ...

class VectorIndex(Protocol):
    def build(self, vectors: np.ndarray, ids: list[str]) -> IndexReport: ...
    def search(self, query: np.ndarray, k: int, allow: set[str] | None) -> list[Hit]: ...

class SearchProvider(Protocol):
    def search(self, query: str, max_results: int) -> list[WebResult]: ...

class RunManager:
    def start(self, question: str, settings: SessionSettings) -> str: ...
    def resume(self, run_id: str, decisions: dict[str, ApprovalDecision]) -> None: ...
    def cancel(self, run_id: str) -> None: ...
    def status(self, run_id: str) -> RunStatus: ...
```

### 8.2 UI layout

- **Left:** navigation, profile, strategy switches, limits.
- **Centre:** chat, answer with citations, approval prompts, expandable timeline.
- **Right:** live context window (stacked bar), latest operation card, agent status.

The agent graph uses Plotly, whose charts report clicks back to Streamlit, so clicking a node opens its
details. Light theme from `.streamlit/config.toml`. Motion is limited to before-and-after cards.

---

## 9. Dependencies

Resolved together and installed cleanly in a throwaway Python 3.12.11 environment on this Mac on
24 December 2026 (106 packages, 596 MB, `uv pip check` reports no conflicts) **[probed]**.

| Package | Version | Role |
|---|---|---|
| langchain | 1.7.1 | `create_agent`, middleware |
| langchain-core | 1.9.6 | Messages, tools, vector store types |
| langgraph | 1.3.6 | Graphs, streaming, interrupts |
| langgraph-checkpoint | 4.4.2 | `InMemorySaver` |
| langchain-anthropic | 1.9.3 | Claude |
| langchain-openai | 1.8.11 | OpenAI and DeepSeek (compatible API) |
| langchain-text-splitters | 1.2.0 | Splitters |
| langchain-tavily | 0.2.18 | Web search |
| langsmith | 0.18.3 | Optional tracing |
| streamlit | 1.69.0 | UI |
| pydantic / pydantic-settings | 2.14.4 / 2.16.4 | Schemas, settings |
| faiss-cpu | 1.16.1 | Vector indexes |
| rank-bm25 | 0.2.2 | Sparse search |
| fastembed / onnxruntime | 0.10.0 / 1.32.0 | Local embeddings and reranker |
| pypdf | 7.4.2 | PDF parsing |
| plotly | 7.3.0 | Charts |
| numpy / pandas | 2.5.5 / 3.1.2 | Arrays, tables |
| httpx | 0.29.0 | GitHub downloads |
| pytest / pytest-cov / ruff | 9.2.0 / 7.1.0 / 0.17.8 | Tests, lint |

`langchain` 1.7.1 requires `langgraph >=1.3.2,<1.4`, so those two must be upgraded together. `pyproject.toml`
will use bounded ranges, and `uv.lock` will fix exact versions.

Your course repo is on slightly older versions (`langchain` 1.5.2, `langgraph` 1.2.24). ContextLab has its own
environment, so neither affects the other.

**Left out on purpose**

| Package | Reason |
|---|---|
| langchain-community, langchain-classic | We need our own FAISS and BM25 wrappers, so these would add weight without use |
| sentence-transformers | Pulls in PyTorch, which is heavy for an 8 GB Mac; `fastembed` offers the same MiniLM models on ONNX |
| streamlit-agraph | Last released January 2023 |

---

## 10. API choices that would be easy to get wrong

| Choice | Reason |
|---|---|
| `graph.stream(..., version="v2", subgraphs=True)` | One consistent part format. `stream_events(version="v3")` is **deprecated** and will be removed **[docs]** |
| `create_agent`, not `create_react_agent` | `create_agent` is the v1 way to build agents and the one that takes middleware |
| Custom events through the runtime's stream writer | They arrive live from parallel subagents, tagged with a namespace **[probed]** |
| Checkpoint allowlist for our Pydantic types | Unlisted types trigger a warning now and will be blocked later; when blocked they come back as plain dicts **[probed]** |
| Avoid beta middleware (`ToolSearchMiddleware`, `ModelRouterMiddleware`) | Their API may change without notice, and the selection step must be ours to visualise |

---

## 11. Trade-offs and limitations

| Decision | Cost |
|---|---|
| In memory only | Restart loses documents, memory and history; one process only |
| Worker thread plus polling | Up to about 0.4 s delay |
| Our own context middleware | More code than using the built-in summarisation middleware, but the built-in one overwrites state, which would break before-and-after views |
| Small local models | Fast and private, but English-focused and less accurate than large hosted ones |
| Estimated category token counts | Only the total is exact, because providers do not report a split |
| Python threads | CPU-heavy work such as embedding slows the UI while it runs |
| `pypdf` | Weak on tables and multi-column pages; no OCR |

Not in scope: user accounts, deployment, running uploaded code, private GitHub repositories, images and audio.

---

## 12. Sources

- [Custom middleware](https://docs.langchain.com/oss/python/langchain/middleware/custom) and [built-in middleware](https://docs.langchain.com/oss/python/langchain/middleware/built-in)
- [LangGraph streaming](https://docs.langchain.com/oss/python/langgraph/streaming) and [moving off event streaming](https://docs.langchain.com/oss/python/migrate/event-streaming)
- [Interrupts](https://docs.langchain.com/oss/python/langgraph/interrupts), [subgraphs](https://docs.langchain.com/oss/python/langgraph/use-subgraphs), [fault tolerance](https://docs.langchain.com/oss/python/langgraph/fault-tolerance), [changelog](https://docs.langchain.com/oss/python/releases/changelog)
- [Streamlit threading](https://docs.streamlit.io/develop/concepts/design/multithreading) and [fragments](https://docs.streamlit.io/develop/api-reference/execution-flow/st.fragment)
- [Claude reasoning-block prefix checks](https://platform.claude.com/docs/en/build-with-claude/preserved-thinking/prefix-checks)
- Package metadata from PyPI, 24 December 2026
