# ContextLab: Context Engineering

Status: written, offline tests pass, not tried with a real model yet. See [IMPLEMENTATION_PLAN.md](IMPLEMENTATION_PLAN.md).

---

## 1. The idea

The saved messages only grow, and nothing edits them. Each model call gets a **window** built fresh from them: a
list of items, each with a category, a token count, a trust level and, for tool calls, a group.

LangChain's `SummarizationMiddleware` replaces messages in the saved state. That suits production, but then "before"
is gone, and showing before and after is the point here.

---

## 2. The pipeline

`ContextEngine.prepare(window)` returns the messages for the model and the same content as labelled blocks.

```mermaid
flowchart TB
  A[Window] --> B[Quarantine] --> C[Deduplicate] --> D[Relevance filter] --> E[Prune stale]
  E --> F[Failure checks] --> G[Extract] --> H[Offload] --> I[Budget]
  I --> J[Compact] --> K[Summarise] --> L[Truncate] --> M[Messages for the model]
```

- Safety first, so held-back text is never summarised into something that looks trusted.
- Free steps come before steps that lose detail or cost a model call.
- Compact, summarise and truncate act only when the window is over its limit.

The default working limit is 16,000 tokens and can be set from 2,000 up. It is a **teaching limit**, so that something
happens on screen. The model accepts far more. Every step can be switched off under Settings.

---

## 3. The steps

Whatever leaves a window is first saved in the scratchpad.

| Step | What it does | Model call |
|---|---|---|
| Quarantine | Replaces order-like sentences in untrusted text with a marker | no |
| Deduplicate | Merges exact copies, and near copies: similarity 0.95, word overlap 0.9 and the same numbers | no |
| Relevance filter | Drops sources and memories that score low. Two sources always stay | no |
| Prune stale | An older result of the same call becomes a one-line note | no |
| Failure checks | Section 4 | no |
| Extract | From sources over 800 tokens, keeps the best third of the sentences and their neighbours, word for word | no |
| Offload | Moves older tool results over 1,500 tokens out, leaving a reference and a short preview | no |
| Budget | Compares the window with the limit and names categories over their usual share | no |
| Compact | Turns older messages into one record: goal, facts, decisions, open items. The record is reused | yes |
| Summarise | Shortens the one largest item | yes |
| Truncate | Cuts the longest items, keeping the start and end | no |

Outside the pipeline, once per task or when it happens: **isolation** (an agent sees only its task), **tool
selection**, **restoration** (an agent opens a reference), **memory retrieval** and **memory writing**.

### Checks after every step

An operation only returns a new window. The runner compares it with the old one and refuses it if an item vanished
or changed without being reported, a protected item changed, a tool call lost its result, or trust went up. The last
good window is then used, and the event says `failed`.

System text, the current question, the task and the newest tool results are protected. The newest result can still
be moved out or cut if it alone would not fit.

---

## 4. Failure modes

These are **signals, not proof**, and the screen says "possible".

| Failure | Meaning | Signal | Response |
|---|---|---|---|
| Rot | Quality drops as the window fills | Over 80% of the limit | Shown |
| Poisoning | Hostile or false text is believed | Text was held back | Quarantine |
| Clash | Sources disagree | Similar sources with different numbers | The model is told to report both |
| Confusion | Too much on offer | Tool definitions over 30% of the limit | Shown |
| Distraction | Old talk crowds out the question | Old messages over half of the window | The model is told to focus |

A repeated identical tool call is refused outright.

**Detection will miss attacks**, so nothing depends on it: untrusted text never enters the system message, its tags
cannot be closed from inside, limits and approvals are decided in code, no tool can write or send, and documents
cannot create memories. The checks look for English phrases only.

---

## 5. Scratchpad

A dictionary per session. References look like `sp://area/hash`. Each agent task has its own area and can open only
its own references, a page of 4,000 characters at a time. Trust is carried over.

---

## 6. Memory

| Kind | Holds | Where |
|---|---|---|
| Short-term | This chat | LangGraph checkpoints, `InMemorySaver` |
| Semantic | Facts about the user and their work | `InMemoryStore` |
| Episodic | Which agents answered a question, and whether there were gaps | `InMemoryStore` |
| Procedural | How the user wants answers | `InMemoryStore`, after approval |

**Reading.** `0.6 × similarity + 0.2 × recency + 0.2 × importance`, best 5. Recency halves every 24 hours. Instructions
always apply, so they need not match the question.

**Writing.** After an answer, one small model call looks at the **user's own message only**, never at documents or
replies. The same text updates the old record, a correction replaces it (the old one is kept, unused), and anything
else is added. An instruction is saved only after a yes.

---

## 7. Limits of this design

- Relevance comes from a small model, or from shared words when that model is not downloaded. It can drop something
  that mattered. That is why originals are kept.
- Compaction and summaries can lose facts, and they cost tokens. In short chats that costs more than it saves. The
  evaluation measures it.
- Changing earlier text can also reset the provider's prompt cache, so fewer tokens does not always mean a lower bill.
- The inspector shows what was handed to LangChain's model class, not how it is formatted on the wire.
