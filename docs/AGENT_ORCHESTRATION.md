# ContextLab: Agent Orchestration

Status: written, offline tests pass, not tried with a real model yet. See [IMPLEMENTATION_PLAN.md](IMPLEMENTATION_PLAN.md).

---

## 1. The graph

The planner is a hand-built LangGraph `StateGraph` (`src/graphs/chat.py`). The specialists are built with
LangChain's `create_agent` and called from its nodes. Fixed steps can be tested and drawn. Open-ended work happens
inside the specialists.

```mermaid
flowchart TB
  S([start]) --> prepare --> load_memory
  load_memory -- agents --> plan
  load_memory -- fixed search --> retrieve --> answer
  load_memory -- nothing to use --> answer
  plan -- simple --> answer
  plan -. Send .-> documents & code & web
  documents & code & web --> gather
  gather -. more tasks .-> documents & code & web
  gather --> verifier
  verifier -. follow-ups .-> documents & code & web
  verifier --> answer --> save_memory --> E([end])
```

Nodes decide and record a `routing` event. The edge function only turns that decision into the next step.

The offline demo model cannot plan, so in agents mode it falls back to the fixed search and says so.

---

## 2. State

`messages` holds the visible chat. Everything else belongs to one question and is reset at its start: route,
memories, sources, tasks, findings, verifier rounds and gaps. Tasks and findings merge **by id**, so parallel agents
cannot overwrite each other and a repeated step does not add a copy.

What is shared by the agents of one run, such as counters, limits and numbered sources, sits on the `RunBoard`.
LangGraph runs a paused step again from its start, so these must not live in the step.

---

## 3. Who does what

| Part | Built as | Does |
|---|---|---|
| Planner | Nodes `plan`, `gather`, `answer` | Splits the work into at most 5 tasks, starts up to 3 at a time, writes the answer |
| Documents | Agent | Searches documents, up to 3 times, changing words or strategy when results are weak |
| Code | Agent | Lists, greps, searches and reads code, uploaded or from a public GitHub repository |
| Web | Agent | Searches the web, compares independent sites, marks single-source claims |
| Email | Agent | Searches and reads the user's Gmail. It cannot send, change or delete |
| Verifier | Node | Checks findings against their sources and can ask for 2 follow-up tasks |
| Memory | Two nodes and a service | Reads before, writes after |

The model proposes a plan, and code checks it: only agents that can work now, at most 5 tasks, and a task can only
wait for an earlier one, so there are no loops. The code worker is offered when code is loaded or the question has a
github.com link. The web worker is offered only with a Tavily key,
the email worker only while Gmail is connected.

**An agent sees only its task** and the findings of tasks it waited for. It never sees the chat, the plan or other
agents. It hands back a short text with source ids. Code checks those ids.

The **verifier** starts with checks in code (cited ids exist, gaps were named), then asks the model whether the sources
support the claims. It can send work back up to 5 times, straight to the workers. Then the answer goes out with its gaps named.

---

## 4. Tools

| Agent | Tools |
|---|---|
| Documents | `search_documents`, `get_surrounding_text`, `list_documents` |
| Code | `list_files`, `grep_code`, `search_code`, `read_lines`, `load_github_repo` |
| Web | `web_search` |
| Email | `search_email`, `read_email` |
| All | `read_scratchpad`, `find_tools`, `list_scratchpad` |

**Selection**, once per task: tools of this agent, minus those that cannot work now, ranked by how well their
description fits the task, best 4, plus `read_scratchpad` and `find_tools`. The screen shows why each other tool was
left out. `find_tools` can add more. A call to a tool that was not offered is refused.

---

## 5. The middleware

One class, `ObservedAgent` in `src/middleware/agent.py`:

- `wrap_model_call` applies the limits, offers the chosen tools, runs the context engine on a copy of the messages,
  and records and times the call. The agent's saved messages stay as they were.
- `wrap_tool_call` refuses tools that were not offered and exact repeats, asks for approval, then runs and records the
  call. Tool errors go back to the agent as text it can react to.

---

## 6. Approvals

| Action | Asked |
|---|---|
| Download a GitHub repository | Every time |
| Search the web | Once per question. Every time while Gmail is connected, so an email cannot leak into a search |
| Remember an instruction | Every time |

LangGraph's `interrupt()` pauses the graph. The chat column shows the action with **Allow** and **Don't allow**, and the
arguments can be changed first. The answer resumes exactly that pause.

The built-in `HumanInTheLoopMiddleware` was the first plan. Calling `interrupt()` ourselves lets "once per question"
and the refusals run before the pause, in one place.

- The paused step runs again from its start, so nothing with an effect comes before the pause.
- `interrupt()` works by raising an exception, so our error handling lets it through.
- Waiting does not count towards the time limit. A pause survives a page change, not a restart.

---

## 7. Limits

| Limit | Default | When reached |
|---|---|---|
| Model calls per agent | 8 | The last one must give a finding |
| Tool calls per agent | 12 | As above |
| Document searches per task | 3 | The agent answers with what it has |
| Loops back from the verifier | 5 | The answer names its gaps |
| Time per question | 360 s | No new tasks; agents finish |
| Tokens per question | 300,000 | As above |
| LangGraph recursion limit | 120 | A safety net that should never be reached |

Limits are checked between steps, so a question can go somewhat over them.

| Failure | Response |
|---|---|
| Busy, overloaded or unreachable provider | 3 attempts with growing waits, each shown |
| Wrong key or bad request | No retry, a clear message without the key |
| Unreadable structured reply | Asked once more, then the step's fallback |
| An agent fails | Its tasks are marked, tasks waiting for it are skipped, the others go on |

---

## 8. The Agents page

The picture is drawn from the compiled graph, coloured by events. Below it: tasks, decisions with their reasons, and
tool calls with attempts. The slider replays a finished run event by event.

---

## 9. Cost

Agents use several times more calls than one search. For a simple question that is waste. The planner answers
greetings directly, and the evaluation compares the approaches.
