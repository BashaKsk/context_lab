# ContextLab: Architecture

Status on 24 December 2026: **all eight phases are written and the offline tests pass. The agents,
memory and evaluation have not been tried with a real model.** [IMPLEMENTATION_PLAN.md](IMPLEMENTATION_PLAN.md) lists what is checked and what is not.

| Document | Covers |
|---|---|
| **ARCHITECTURE.md** (this file) | The whole design, search, sessions, models, security |
| [CONTEXT_ENGINEERING.md](CONTEXT_ENGINEERING.md) | How each model call's context is built, and memory |
| [AGENT_ORCHESTRATION.md](AGENT_ORCHESTRATION.md) | The planner graph, agents, tools, approvals, limits |
| [EVENT_SCHEMA.md](EVENT_SCHEMA.md) | Events, token counts, redaction, what draws what |
| [IMPLEMENTATION_PLAN.md](IMPLEMENTATION_PLAN.md) | Phases, acceptance criteria, what is untested |

**[probed]** marks something checked earlier with a short script against the installed versions, using a fake
model.

---

## 1. What it is

A Streamlit app where someone adds documents or code, asks a question, and watches how the context for each model
call is put together, cut down, moved out and brought back while agents work on the answer.

1. **Nothing on screen is invented.** Every picture is drawn from an event recorded by code that really ran.
2. **The original is never edited.** Each model call gets a fresh *projection* of the saved messages.
3. **Every technique is a switch.**
4. **One session cannot see another.**

---

## 2. High-level design

```mermaid
flowchart TB
  subgraph UI["Streamlit page"]
    MAP[Live system map]
    CTX[Context window]
    TL[Timeline page]
    CHAT[Chat column<br/>and approvals]
  end
  subgraph SESSION["SessionContext, one per browser session"]
    RM[RunManager<br/>worker thread]
    EL[EventLog]
    SS[SnapshotStore]
    KB[KnowledgeBase<br/>chunks, FAISS, BM25]
    MEM[MemoryService]
    PAD[Scratchpad]
    CODE[CodeBase]
    CP[InMemorySaver]
  end
  subgraph CORE["Orchestration, in the worker thread"]
    SG[Planner graph]
    AG[Documents, Code, Web, Email]
    MW[ObservedAgent middleware]
    CE[ContextEngine]
  end
  EXT[DeepSeek, Tavily, GitHub, Composio]

  CHAT -->|ask, stop, approve| RM --> SG --> AG --> MW --> CE
  SG --> CE
  SG --> MEM
  AG --> KB
  AG --> CODE
  CE --> PAD
  SG --> CP
  MW --> EXT
  CE -.events.-> EL
  CE -.full text.-> SS
  EL -.polled.-> UI
```

### Layers

| Layer | Folders | May import |
|---|---|---|
| UI | `app.py`, `pages/`, `src/ui/` | everything below |
| Orchestration | `src/graphs/`, `src/agents/`, `src/middleware/`, `src/tools/`, `src/evaluation/` | domain, foundation |
| Domain | `src/rag/`, `src/context_engineering/`, `src/memory/`, `src/scratchpad/` | foundation |
| Foundation | `src/schemas/`, `src/events/`, `src/config/` | libraries only |

Only the UI layer may import `streamlit`. A test enforces that.

---

## 3. One screen

The workspace fills the window. A sidebar on the left holds the model, files, Gmail and settings. The chat runs along the
right side at full height. Between them is the system map: user, harness with its agents, context window, model and response, and below them the tools, hooks, data sources
and memory. A red frame marks what is in use, green what has run. The context window block shows
how full it is and what fills it. Clicking a box
opens a detail page. A run carries on meanwhile.

`src/ui/visualizations/system_map.py` works out every box from recorded events, so a box cannot light up unless that
part ran. The map is a small Streamlit component with real buttons (`system_map.js`, `system_map.css`).

---

## 4. Why the graph runs in a worker thread

Streamlit reruns the whole script when a widget changes, which would end a run started inside it. So `RunManager`
runs the graph in its own thread and only appends to plain Python objects. Pages poll with
`st.fragment(run_every=0.4)` while a run is active, and do nothing when it is not.

- One active run per session.
- **Stop** is checked before every model and tool call and between streamed words. A call already sent finishes first.
- When the graph pauses for an approval, the thread waits for the answer and then resumes the graph.

---

## 5. Sessions

`SessionContext` is created once per browser session and holds its own event log, snapshots, scratchpad, documents,
code, memories, checkpointer and runs. Only the local model weights, the settings and the code itself are shared.

Limits per session: 50 MB of documents, 5,000 chunks, 5,000 events, 600 snapshots, 500 scratchpad entries.

**Everything is lost when the app restarts.** That is what "in memory only" means.

---

## 6. Search

| Step | What is built |
|---|---|
| Reading | PDF (`pypdf`, no OCR), Markdown with headings, plain text |
| Chunking | Fixed, recursive, semantic (90th percentile of sentence distance), parent-child |
| Vector index | FAISS: FLAT, HNSW, IVFFlat |
| Keywords | BM25Plus with stemming |

**Removing a document rebuilds the index**, because HNSW cannot delete. **IVFFlat** needs `nlist ≤ count // 39`; under
156 chunks the app builds FLAT and says so. A filtered IVFFlat search looks in all lists, and a filtered HNSW search
compares vectors directly, because both missed matches otherwise **[probed]**.

```mermaid
flowchart LR
  Q[Question] --> PRE[Rewrite, decompose,<br/>multi-query, HyDE]
  PRE --> D[Vectors]
  PRE --> B[BM25]
  D --> F[RRF, k = 60]
  B --> F
  F --> R[Rerank] --> G[Grade] --> K[Dynamic top-K] --> P[Parents] --> C[Compress] --> E[Sources]
```

| Way of answering | What runs |
|---|---|
| **No search** | Straight to the model |
| **Vanilla** | Vector search, top 4 |
| **Advanced** | Rewrite, both searches, RRF, rerank, dynamic top-K, compression |
| **Agents** | The documents worker chooses the search, and may search again |

Without the two local models (about 147 MB, downloaded only when the user clicks), vector search and reranking are
skipped and keyword search takes over. The page says so.

**Citations.** Sources get short ids such as `[S3]`. Code checks that every cited id was really sent. In agents mode the
verifier also judges whether the source supports the claim.

---

## 7. Models

| Role | Used for | Thinking |
|---|---|---|
| main | The final answer | `CONTEXTLAB_THINKING`, "low" by default |
| worker | Planning, agents, verifier: the main model's name | off |
| utility | Rewriting, grading, compaction, memory extraction, the evaluation's judge | off |

The default for all three is `deepseek:deepseek-flash`. For deployment, set `CONTEXTLAB_MAIN_MODEL` to
`deepseek:deepseek-v4-pro`. OpenAI works too. An offline demo model gives scripted replies without a key.

What is particular to DeepSeek sits in `src/config/models.py`:

| Difference | Handling |
|---|---|
| Structured output works through function calling, with thinking off | `method="function_calling"` |
| With tools in the request, all earlier `reasoning_content` must be sent back, or the request fails | Calls with tools run with thinking off, so there is none |
| Streamed usage is missing by default on a compatible endpoint | `stream_usage=True` |
| It documents `max_tokens`, not OpenAI's newer name | Sent in the request body |

Structured replies are validated with Pydantic and asked for a second time if unreadable. Then the step's own
fallback applies: a failed plan becomes one task, a failed grade keeps the passage.

---

## 8. Security and privacy

| Risk | Control |
|---|---|
| Orders hidden in documents, code, web pages | Marked as data, never placed in the system message, obvious cases held back. No tool can write, send or run anything |
| Secrets on screen | Redaction before an event or snapshot is stored |
| Code | Read and searched, **never executed** |
| GitHub | Public repositories only, asked first, unpacked in memory, with size, link and path checks |
| Web | Search results only, asked first, no page is opened |
| Replies | Images are shown as links, so a planted image address cannot leak the chat |
| LangSmith | Off unless switched on, because it sends prompts and documents away |

Questions, and the passages chosen for them, are sent to the model provider. Whole files are not.

---

## 9. Files

```
app.py, pages/            the workspace and its detail pages
src/config/               settings, providers
src/schemas/              shared data types
src/events/               events, emitter, log, snapshots, redaction, token counts, every model call
src/rag/                  reading, chunking, indexes, search pipeline, citations
src/context_engineering/  window, the five techniques, engine
src/memory/               long-term memory, extraction
src/scratchpad/           originals of what left a window
src/tools/                registry, catalog, code reader, web search
src/middleware/           ObservedAgent
src/agents/               specialists, planner and verifier
src/graphs/               planner graph, runner, session, run board
src/evaluation/           questions, metrics, judge, runner
src/ui/                   components and pictures
data/evaluation/          invented documents and the golden questions
tests/                    unit, rag, graph, evaluation, ui
```

---

## 10. Choices and their cost

| Choice | Cost |
|---|---|
| In memory only | A restart loses everything; one process |
| Worker thread and polling | Updates arrive in steps of about 0.4 s |
| Our own middleware, not the built-in summariser | More code, but the built-in one overwrites history, and then there is no "before" to show |
| FAISS and BM25 used directly | More code, but control over index type and filters |
| Small local models | Private and light, but mainly English and less accurate than large hosted ones |
| `graph.stream(version="v2")` | `stream_events` v3 is deprecated |

Not in scope: accounts, deployment, running code, private repositories, images and audio.
