# ContextLab: Event Schema

Events are the contract between the engine and the screen. The screen may only draw what an event says, and an event
may only say what the code measured.

---

## 1. The path of an event

```mermaid
flowchart LR
  OP[A step runs] --> EM[EventEmitter<br/>times it] --> W[LangGraph stream] --> RM[RunManager thread]
  OP --> SNAP[SnapshotStore<br/>full text, redacted]
  RM --> LOG[EventLog<br/>redacts, numbers] --> UI[The page polls]
```

The runner asks for the stream modes `custom`, `messages`, `tools`, `updates` and `checkpoints`. It uses `custom` (our
events), `messages` (the answer as it is written) and `checkpoints` (chat saves).

---

## 2. Rules

1. **Operations cannot report on themselves.** The runner compares the window before and after.
2. **The books must balance.** Every item is kept, removed, moved out or transformed.
3. **No change is reported as no change**, with the reason.
4. **Every count says how it was obtained.**
5. **Explanations of context steps come from templates** filled with measured values. The plan's and the critic's one-line
   summaries are written by the model.
6. **No private reasoning** is stored or shown.

---

## 3. Fields of every event

`event_id`, `seq`, `timestamp`, `run_id`, `session_id`, `agent_name`, `step`, `task_id`, `namespace`, `span_id`,
`status` (started, completed, failed, skipped, cancelled), `duration_ms`, `attempt`, `dedupe_key`, `replayed`.

The definitions are in `src/events/models.py`. Unknown fields and kinds are rejected.

| `kind` | Says |
|---|---|
| `run` | The question, model and result |
| `agent` | A step of the graph, or an agent at work on a task |
| `plan` | Tasks and what they wait for |
| `routing` | Where the graph went, and why |
| `model_call` | Model, role, exact context, tokens, time to the first word, attempt |
| `tool_call` | Tool, arguments, size of the result, problem |
| `retrieval` | One search stage: queries, how many in and out, the best hits |
| `context_operation` | One context technique: before, after, what was removed, moved or transformed |
| `budget` | Limit, use, what happens next |
| `memory` | Read, added, updated, replaced, rejected |
| `critique` | Verdict, problems, conflicts, follow-up tasks |
| `approval` | What was asked, and the answer |
| `checkpoint` | LangGraph saved the chat |

A context operation names its technique: deduplication, pruning, extraction, truncation, compaction, summarization,
scratchpad offloading, context restoration, context isolation, dynamic tool selection, relevance filter, memory
retrieval, memory write, token budgeting, quarantine or failure check.

Events carry short previews. The full, redacted text is kept once, in the `SnapshotStore`.

---

## 4. Order, retries and pauses

- Parallel agents finish in any order. `seq`, given by the log under a lock, is the only order used.
- Each attempt of a call is its own event.
- After an approval LangGraph runs the paused step again. An event with the same `dedupe_key` is marked `replayed` and
  left out. The `span_id` is worked out from the same parts, so the end of a resumed step still finds its start. Its
  duration counts from the resume.

---

## 5. Token counts

| Method | Source | Shown as |
|---|---|---|
| `provider_usage` | The provider's own count | A plain number |
| `approximate` | 4 characters per token, rounded up | A number with `~` |

After a call the **total** is the provider's. The **split by category** is always an estimate, scaled to that total. Before and
after a context step are measured the same way, so savings are like for like.

---

## 6. Redaction

It runs before anything is stored.

| Found | Shown as |
|---|---|
| Our own configured keys | `[REDACTED:configured_secret]` |
| Common key formats, bearer tokens, private keys, passwords | `[REDACTED:credential]` |
| Email addresses, phone and card numbers | `[REDACTED:pii]`, can be switched off |

Only the stored and displayed copy changes. **The model still receives the original text.** Patterns miss some secrets.

---

## 7. From event to picture

Each technique has its own picture in `src/ui/visualizations/patterns.py`, drawn from one event and its snapshots.

| Technique | Picture |
|---|---|
| Deduplication | Copies joining into one card |
| Pruning, relevance filter | Cards, with the removed ones struck out and the reason |
| Extraction | The source text with the kept passages highlighted |
| Truncation | A bar cut at the limit |
| Compaction, summarisation | Many cards becoming one |
| Offloading, restoration | Window and scratchpad side by side |
| Isolation | What the agent got, and what it did not |
| Tool selection | All tools as chips, the chosen ones filled |
| Memory | Cards moving in, or into their lanes |
| Quarantine | The held-back text behind a warning border |

The live context window is one stacked bar in seven categories: system instructions, your message, conversation
history, tool definitions, tool outputs, retrieved documents and memories.
