# ContextLab: Implementation Plan

Status: **proposal, waiting for approval.** Nothing has been built yet.
Written 24 December 2026. **[probed]** and **[docs]** are explained in [ARCHITECTURE.md](ARCHITECTURE.md).

---

## 1. Decisions needed from you

Each has a recommendation, so "go with your picks" is a complete answer.

| # | Decision | Recommendation | Alternative |
|---|---|---|---|
| 1 | Which model to use | Claude: Opus 5.6 for main work, Haiku 5.5 for small steps | DeepSeek for everything, or Haiku 5.5 for everything (cheapest Claude option) |
| 2 | Git and backup | Local git repo now, plus a **private** GitHub remote | Local git only |
| 3 | Where the virtual environment lives | Outside Documents, in `~/.venvs/contextlab` | Inside the project (about 600 MB in a synced folder) |
| 4 | Approval prompts | Ask before GitHub downloads and web searches | Never ask |

**On 1.** Rough cost per multi-agent question, assuming 4 main calls and 8 small calls, each with 4,000 tokens in
and 500 out, at Anthropic's listed prices:

| Setup | Approximate cost per question |
|---|---|
| Opus 5.6 main, Haiku 5.5 utility | $0.11 |
| Opus 5.6 for everything | $0.31 |
| Haiku 5.5 for everything | under $0.01 |
| DeepSeek | not checked |

These are estimates; real numbers come from Phase 6. Your course `.env` has an `ANTHROPIC_API_KEY` entry, and I have
not tested whether it works. Your notes say DeepSeek worked in October and that the OpenAI and Groq keys have
expired. Models are set in `.env`, so this can change at any time. Opus 5.6 requires 30-day data retention on
Anthropic's side.

**On 2 and 3.** Your Documents folder was found emptied on 19 December, so a copy somewhere else matters. I will not
create a remote or push anything until you say yes. The environment moves with one setting,
`UV_PROJECT_ENVIRONMENT`, which I confirmed `uv` respects **[probed]**.

---

## 2. How each phase works

1. Build only that phase.
2. Run its tests and check its acceptance criteria.
3. Report what passed, what failed and what was not checked.
4. **Stop and wait for approval.**

**Definition of done for every phase**
- All tests pass offline, with no API key and no network.
- `ruff` is clean, and only UI code imports Streamlit.
- The app starts and every page opens without an error.
- A manual check in a real browser.
- Docs updated where the design changed.

### Testing approach

| Level | How |
|---|---|
| Unit | Plain functions and operations |
| Graph | Real LangGraph with a **scripted fake model**, so routing, retries and approvals are repeatable |
| UI | Streamlit's `AppTest`, which handled navigation and separate sessions in a probe **[probed]** |
| Live | Few, marked `live`, skipped by default, run only when you agree because they cost money |

A deterministic fake embedding model keeps tests offline and fast. Tests with real local models are marked `models`.

---

## 3. Phases

### Phase 1: Foundation

**Build:** project files, settings, provider profiles, `SessionContext`, event models, emitter, `EventLog`,
`SnapshotStore`, redaction, token counter, `RunManager`, the single-screen workspace with its live system
map, detail pages opened from it (unbuilt parts say "Phase N"), light theme. A small two-node demo graph, labelled as a demo, proves the streaming path.

**Tests:** event round trips; ordering under 8 threads; redaction; settings errors; cancel; two sessions; import rule.

**Accept when**
- [ ] A real model call streams to the page while the timeline fills from real events.
      (Works with the offline demo model. Still needs a run with your API key.)
- [x] Changing page during a run does not stop it.
- [x] Two browser windows show no shared data.
- [x] Cancel stops at the next step, and the app stays usable.
- [x] A missing or wrong key gives a clear message that does not contain the key.
- [x] A planted fake secret appears nowhere in events or snapshots.

### Phase 2: RAG engine

**Build:** parsing, metadata, four chunkers, three FAISS index types, BM25, filters, RRF, reranker, query rewriting,
multi-query, HyDE, decomposition, dynamic top-K, compression, grading, vanilla and advanced profiles, citations, the
Knowledge Base page with a retrieval tester.

**Tests:** chunk boundaries and metadata; RRF against a hand-worked example; IVF at 10, 100, 155, 156 and 700 chunks;
HNSW after deletion; filters on every index; parent deduplication; bad, empty and scanned PDFs.

**Accept when**
- [ ] PDF, Markdown and text files upload, and chunks can be previewed with metadata.
- [ ] All three index types return results, and FLAT fallback is explained on screen.
- [ ] HNSW finds at least 90% of FLAT's top 10 on the test corpus.
- [ ] The retrieval tester shows each stage's ranks without calling an LLM (except the query strategies).
- [ ] Vanilla and advanced answers show citations that open the right chunk.
- [ ] Indexing 1,000 chunks stays under 2 GB of app memory on this Mac.
- [ ] First use says that local models (about 150 MB in total) will be downloaded.

### Phase 3: Context engineering

**Build:** blocks, ledger projection, all operations, budget planner, scratchpad, the middleware stack, failure checks,
quarantine, Context Inspector, one visual per pattern, live stacked token chart.

The renderer also handles the reasoning-block rule here.

**Tests:** every operation alone; books balance on random windows; tool call pairs never split; pinned blocks never
change; trust never rises; offload then restore gives identical text; state is unchanged by projection; approval
does not repeat events.

**Accept when**
- [ ] A scripted demo triggers every context pattern except tool selection and memory (Phases 4 and 5), each with its own visual.
- [ ] The inspector's "after" view matches the request received by the fake model, exactly.
- [ ] A 20-turn chat stays under a 4,000-token working limit.
- [ ] With context engineering off, the request equals the ledger.
- [ ] Estimates are labelled, and category totals add up to the provider's total.
- [ ] A live multi-step run with edited history succeeds on the chosen Claude model (needs your OK; costs cents).

### Phase 4: Agentic RAG

**Build:** tool registry, tool selection, `find_tools`, the Knowledge agent, strategy choice, grading loop, corrective
retrieval, citation verification.

**Tests:** scripted loops (good first time, good after refinement, never good); loop limits; refusal of tools that were
not offered; made-up citations are caught.

**Accept when**
- [ ] The full registry and the chosen subset are shown for a real task.
- [ ] A question answered only after refinement shows both attempts.
- [ ] A question the documents cannot answer gets "not found", with no invented citation.
- [ ] "Hello" triggers no retrieval.
- [ ] Repeating the same search is refused.

### Phase 5: Memory

**Build:** memory service, extraction, gate, scoring, deduplication, replacement, Memory Inspector, checkpoint viewer.

**Tests:** score formula; update, replace and add; untrusted text cannot become an instruction; sessions isolated;
delete works.

**Accept when**
- [ ] A fact told in one conversation is used in a new one in the same session, and the event shows it entering the window.
- [ ] Correcting a fact retires the old one, and both are visible.
- [ ] A document containing "always reply in French" changes nothing.
- [ ] Saving an instruction asks first.
- [ ] A second session sees no memories.

### Phase 6: Multi-agent orchestration

**Build:** supervisor graph, coding and research agents, critic, parallel dispatch, approvals, limits, Agent Graph page
with replay.

**Tests:** every route; dependencies; one failing agent; two approvals at once; critic limit; archive safety (path
tricks, oversized files, symlinks); drawn graph equals compiled graph.

**Accept when**
- [ ] A question needing documents and web runs two agents at overlapping times, shown by their timestamps.
- [ ] Each agent's window is shown, and neither contains the other's messages.
- [ ] The critic sends work back at least once in the scripted demo, and never more than twice.
- [ ] Reject, edit and approve all work, including after changing page.
- [ ] One agent failing still gives a partial, labelled answer.
- [ ] Code answers cite real files and lines.
- [ ] Real cost per question is measured and compared with section 1.

### Phase 7: Evaluation

**Build:** a small corpus and about 25 questions with evidence phrases, in the format your `eval_set.json` already uses;
metrics; judge; Evaluation Lab with run estimate, progress and export.

| Area | Metrics |
|---|---|
| Retrieval | hit@k, MRR, precision@k, using evidence phrases (no LLM) |
| Answers | Correct, and supported by evidence, scored by a judge model different from the main one |
| Efficiency | Tokens (context engineering counted separately), median and 95th percentile latency, model calls |
| Failure rates | Unsupported claims, planted attacks followed, conflicts missed, repeated calls |

**Comparisons:** vanilla, advanced and agentic; context engineering on and off, on long conversations.

**Tests:** metrics against hand-worked examples; every evidence phrase exists in the corpus; interrupted runs keep
finished rows.

**Accept when**
- [ ] All comparisons run from the UI, after showing the expected number of calls.
- [ ] Results show per-question rows as well as averages, with ranges, not only single numbers.
- [ ] You have hand-checked at least 10 judge scores, and the agreement rate is shown.
- [ ] Results are reported as they come out, including where a simpler method wins.

With 25 questions, small differences are noise. The page will say so.

### Phase 8: Documentation

**Build:** README, setup, architecture diagrams, design decisions, demo scenarios, troubleshooting.

**Accept when**
- [ ] A fresh clone starts by following the README only.
- [ ] Each demo scenario has been run and matches what is written.
- [ ] Docs match the code (names, defaults, graph).

---

## 4. Order and dependencies

```mermaid
flowchart LR
  P1[1 Foundation] --> P2[2 RAG]
  P1 --> P3[3 Context]
  P2 --> P3
  P3 --> P4[4 Agentic RAG]
  P2 --> P4
  P3 --> P5[5 Memory]
  P4 --> P6[6 Multi-agent]
  P5 --> P6
  P6 --> P7[7 Evaluation]
  P7 --> P8[8 Docs]
```

Phase 3 carries the most risk and the most value. If time runs short, Phases 1 to 4 already make a complete,
demonstrable app.

---

## 5. Risks

| Risk | Likelihood | Mitigation |
|---|---|---|
| Edited history rejected by newer Claude models | Medium | Renderer rule, tested live in Phase 3; Haiku or DeepSeek through `.env`. Haiku 5.5 has the same check **[docs]** |
| Files lost from Documents again | Unknown cause | Git remote (decision 2) |
| 8 GB of memory is tight | Medium | Small ONNX models, caps, measured in Phase 2 |
| Polling makes the page flicker or feel slow | Medium | Tried in Phase 1, before anything depends on it |
| LangChain changes quickly | High | Exact lock file; no beta features; streaming code kept in one module |
| Failure-mode checks give false alarms | High | Labelled "possible", thresholds visible, tuned in Phase 7 |
| Live tests cost money | Low | Off by default, estimate shown first |
| Too much on screen | Medium | One main visual at a time; the rest is expandable |

---

## 6. What has and has not been checked

**Checked by running code** (Python 3.12.11, this Mac, fake model, no API calls)
- All packages in [ARCHITECTURE.md](ARCHITECTURE.md) section 9 install together without conflicts.
- Middleware order, and editing a request without changing saved state.
- Live custom events from two parallel agents, and from a worker thread.
- Two approvals pausing and resuming at once, and the middleware order that avoids repeated events.
- Retry attempt numbers, the recursion limit, checkpoint type allowlist, checkpoint after a stopped run.
- FAISS limits for all three index types, with filters.
- Memory namespaces, page navigation with a `pages/` folder, session separation.

**Not checked yet**
- Any real model call, including whether your API keys work.
- The reasoning-block rule on a live Claude model (Phase 3).
- Running the local embedding and reranker models. Only their listed sizes were read, 67 MB and 80 MB (Phase 2).
- Embedding speed and full app memory use (Phase 2).
- How the live page looks in a real browser (Phase 1).

---

## 7. Spec coverage

| Spec section | Where designed | Phase |
|---|---|---|
| 2 Technology and constraints | ARCHITECTURE 3, 4, 6, 9 | 1 |
| 3 Pages | ARCHITECTURE 8.2, EVENT_SCHEMA 7, AGENT_ORCHESTRATION 8 | 1 to 7 |
| 4 RAG | ARCHITECTURE 5 | 2, 4 |
| 5 Context retrieval and management | CONTEXT_ENGINEERING 3, 4, 6 | 3, 4 |
| 5 Failure modes | CONTEXT_ENGINEERING 7 | 3, tuned in 7 |
| 5 Memory | CONTEXT_ENGINEERING 8 | 5 |
| 6 Multi-agent | AGENT_ORCHESTRATION | 6 |
| 7 Events and visuals | EVENT_SCHEMA | 1, 3 |
| 8 UI | ARCHITECTURE 8.2 | 1 onward |
| 9 Folder structure | ARCHITECTURE 8 | 1 |
| 10 Phases | This document | |
| 11 HLD, LLD, state, middleware, pipeline, tests, trade-offs | All five documents | |

**Small differences from the spec, for your approval**
- The spec names LangChain's in-memory vector store as an option. It is used in tests and for tool search; FAISS serves documents.
- The critic is a graph node, not a free-running agent, so its cost stays bounded.
- Evaluation uses our own runner. LangSmith evaluation stays optional, because it sends data to a third party.
