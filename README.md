# ContextLab

Watch an AI agent work: one screen shows the system design, the chat, the context window and the timeline,
and each part lights up as it runs.

**Status:** Phase 1 of 8 (foundation). Grey boxes on the map name the phase they arrive in.

## Run it

```bash
UV_PROJECT_ENVIRONMENT=~/.venvs/contextlab uv sync --python 3.12
~/.venvs/contextlab/bin/streamlit run app.py
```

It starts with an offline demo model that gives scripted replies and is not an AI. For real answers, copy
`.env.example` to `.env`, add one API key, refresh the page and pick a model at the top. Real answers cost money.

## Test it

```bash
~/.venvs/contextlab/bin/pytest
```

Tests never read `.env` and never call a provider.

## Design

[Architecture](docs/ARCHITECTURE.md) · [Context engineering](docs/CONTEXT_ENGINEERING.md) ·
[Agents](docs/AGENT_ORCHESTRATION.md) · [Events](docs/EVENT_SCHEMA.md) · [Plan](docs/IMPLEMENTATION_PLAN.md)
