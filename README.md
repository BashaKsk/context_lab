# ContextLab

Watch AI agents work. One screen shows the system design, the context window and the chat, and each part
lights up as it really runs.

> **Status:** every phase is written. The offline tests have not been run since the newest change (five context techniques
> and a new map), and the agents have not been tried with a real model yet.
> [What is checked and what is not](docs/IMPLEMENTATION_PLAN.md)

## Start it

You need Python 3.12 and [uv](https://docs.astral.sh/uv/).

```bash
UV_PROJECT_ENVIRONMENT=~/.venvs/contextlab uv sync --python 3.12
```

```bash
cp -n .env.example .env
```

Open `.env` and add your DeepSeek key after `DEEPSEEK_API_KEY=`. Then:

```bash
~/.venvs/contextlab/bin/streamlit run app.py
```

Without a key, an offline demo model gives scripted replies. It shows search and context steps, but not agents.

| Optional | What it adds |
|---|---|
| `TAVILY_API_KEY` in `.env` | Web search for the web worker |
| `COMPOSIO_API_KEY` in `.env` | Searching and reading Gmail, for the email worker. Then open Gmail in the sidebar |
| "Download 147 MB" on the Retrieval page | Vector search and reranking, on this computer |
| `CONTEXTLAB_MAIN_MODEL=deepseek:deepseek-v4-pro` | The stronger model |

**Gmail.** ContextLab can only search and read: it has no tool that sends, changes or deletes, and it refuses a login that
Composio does not limit to those two tools. But Composio's shared Google login is approved for full mailbox access only,
so Google's page says so and Composio holds that access. "Disconnect Gmail" takes it back. For a limit that Google keeps
too, make your own Google login at Composio with only the `gmail.readonly` permission and put its id in
`COMPOSIO_GMAIL_LOGIN_ID`. Emails it reads pass through Composio and DeepSeek. Gmail works only on your own computer,
because everyone who opens the app would share the same sign-in.

Real answers use your DeepSeek balance. Agents use several calls per question.

## The screen

- **Left sidebar:** new chat, stop, the model, files, Gmail, settings and evaluation. Fold it away for more room.
- **Middle:** the design: user, harness, context window, model, response, and the tools, hooks, data and memory they
  use. A red frame means in use now, green means it ran. Click a box for its page.
- **Context window, inside the design:** how full it is, what fills it and the space left. Set where compacting starts
  under Settings. The full timeline is on its own page, linked from the Agents page.
- **Right side, full height:** the chat, with the sources and the agent steps under each answer, and questions that need
  your yes.
- **Settings:** agents or a fixed search, memory, and a switch for each of the five context techniques.

## Try this

Add the sample documents first: **Files**, then "Try it with ContextLab's own design docs".

| Ask or do | Look at |
|---|---|
| "Hello" | The planner answers directly. No agent starts |
| "Why does removing a document rebuild the index?" | Documents worker, search stages, verifier, a citation you can open |
| "What is the phone number of the author?" | A plain "not found" |
| Upload a `.py` file, then ask how it works | Code worker, with files and lines |
| "Explain how github.com/owner/name is organised" | A question for your yes, then the download |
| "My project uses Python 3.12." Then New chat, and ask which version | The Memory page |
| "From now on, answer in three bullet points." | It asks before remembering |
| Settings: compact at 2,000. Ask a few long questions | Compacting and cutting, each with its picture |
| Evaluate, "Run the test" | Correctness, relevance, groundedness and retrieval relevance on 5 golden questions |

These have not been run yet.

## If something is wrong

| You see | Do this |
|---|---|
| "Add `DEEPSEEK_API_KEY`" | Add it to `.env`, then refresh the page |
| "The account has no balance left" | Top up at DeepSeek |
| Vector search is skipped | Its models are not downloaded. Keyword search is used |
| Chat and files are gone | The app restarted or its code changed. Everything is kept in memory only |
| The web worker never runs | Add a Tavily key |
| The email worker never runs | Add a Composio key, then connect under Gmail in the sidebar. Do it again after a restart |

## Tests

```bash
~/.venvs/contextlab/bin/pytest
```

They never read `.env` and never call a provider.

## Design

[Architecture](docs/ARCHITECTURE.md) · [Context engineering](docs/CONTEXT_ENGINEERING.md) ·
[Agents](docs/AGENT_ORCHESTRATION.md) · [Events](docs/EVENT_SCHEMA.md) · [Plan and status](docs/IMPLEMENTATION_PLAN.md)
