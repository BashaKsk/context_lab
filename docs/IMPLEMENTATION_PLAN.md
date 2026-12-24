# ContextLab: Plan and status

24 December 2026. All eight phases are written. Phases 3 to 8 were built straight through and tested afterwards: all
163 offline tests pass, and the workspace was checked in a browser with the offline demo model. The agents, memory and
evaluation have **not** been tried with a real model, and the other pages have not been checked in a browser since.

---

## 1. Decisions

| Decision | Choice |
|---|---|
| Model | DeepSeek only. Flash during development, Pro at deployment |
| Git | Local repository now. A private GitHub remote later, only after a yes |
| Python environment | `~/.venvs/contextlab`, outside Documents |
| Approval | Asked before GitHub downloads and web searches, and before saving an instruction |
| Local search models | Not downloaded for now (about 147 MB) |
| Screen | One full-window page, with the chat at full height on the right and everything else to its left |

---

## 2. Status

`[x]` was checked. `[ ]` was not, or not fully.

### Phase 1: Foundation

- [x] A real model call streams to the page while the timeline fills from real events.
- [x] Changing page during a run does not stop it.
- [x] Two browser windows share nothing.
- [x] Stop works, and the app stays usable.
- [x] A missing or wrong key gives a clear message without the key.
- [x] A planted fake secret appears in no event or snapshot.

Much of this code has changed since, so these need checking again.

### Phase 2: Search

All its tests pass.

- [ ] PDF, Markdown and text files upload, and chunks can be previewed.
- [ ] All three index types return results, and the fallback to FLAT is explained.
- [x] HNSW finds at least 90% of FLAT's top 10.
- [x] The search tester shows each stage's ranks without calling a model.
- [ ] Citations open the right passage.
- [ ] 1,000 chunks stay under 2 GB of memory.
- [x] The app says that models will be downloaded, and how large they are.
- [x] Two real questions were answered by DeepSeek Flash with valid citations.

Real vector search and reranking have never run, because the models are not downloaded.

### Phase 3: Context engineering

- [ ] Every technique can be triggered and shows its own picture.
- [ ] The "after" view equals the request the model received.
- [ ] A long chat stays under a small working limit.
- [ ] With context engineering off, the request equals the saved chat.
- [ ] Category totals add up to the provider's total.

### Phase 4: Agentic search and tools

- [ ] All tools and the chosen ones are shown for a real task.
- [ ] A question answered only after a second search shows both attempts.
- [ ] A question the documents cannot answer gets "not found", without an invented citation.
- [ ] "Hello" starts no search.
- [ ] Repeating the same search is refused.

### Phase 5: Memory

- [ ] A fact told in one chat is used in a new one.
- [ ] A correction retires the old fact, and both are visible.
- [ ] A document saying "always reply in French" changes nothing.
- [ ] Saving an instruction asks first.
- [ ] A second session sees no memories.

### Phase 6: Agents

- [ ] A question needing documents and code runs two agents at the same time.
- [ ] Neither agent's window holds the other's messages.
- [ ] The verifier sends work back at least once, and never more than 5 times per question.
- [ ] Allow, change and refuse all work, also after changing page.
- [ ] One agent failing still gives an answer with its gaps named.
- [ ] Code answers cite real files and lines.
- [ ] Web search works (needs a Tavily key).
- [ ] Gmail connects, and the email worker answers from it (needs a Composio key).

### Phase 7: Evaluation

Four metrics, like LangSmith's RAG tutorial: correctness, relevance, groundedness and retrieval relevance. Five golden
questions for each test.

- [x] The RAG test ran once with DeepSeek Flash, started from a script.
- [ ] Both tests run from the page.
- [ ] A person has checked the marks.
- [ ] Results are reported as they come out, also where a simpler method wins.

The judge is DeepSeek Flash too, so it may be kind to its own replies.

### Phase 8: Documentation

- [ ] A fresh copy starts by following the README only.
- [ ] Each demo in the README has been run and matches.
- [x] The docs were rewritten from the code. Nobody has compared them with the running app.

---

## 3. Next: test and fix

1. Run the offline tests again. They passed before the context techniques were cut to five and the map was redrawn.
2. Open the other pages in a browser. The workspace needs another look too, since the map is new.
3. Go through the demos in the README with DeepSeek Flash.
4. Run both tests on the Evaluation page.
5. Tick the boxes above.

Steps 1 and 2 cost nothing. Steps 3 and 4 use the DeepSeek balance.

---

## 4. Risks

| Risk | Answer |
|---|---|
| A lot of code not yet tried with a real model | Section 3 |
| Files lost from Documents again, as on 19 December | A private remote, when wanted |
| 8 GB of memory is tight | Small models, limits per session |
| LangChain changes quickly | Locked versions, no beta features |
| Agents cost more than a search | Limits per question, shown on the Agents page |
