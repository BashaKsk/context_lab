"""The one place where pages reach session state."""

import streamlit as st

from src.config.models import DEMO_MODEL
from src.config.settings import Settings, configure_tracing
from src.graphs.session import SessionContext

_SESSION = "contextlab_session"
_MODEL = "contextlab_model"


def get_settings() -> Settings:
    """Read on every rerun, so a key added to .env works after a refresh."""
    settings = Settings()
    configure_tracing(settings)
    return settings


def get_session(settings: Settings) -> SessionContext:
    session = st.session_state.get(_SESSION)
    # After a code change in dev mode the stored object belongs to the old class, so start fresh.
    if type(session) is not SessionContext:
        session = SessionContext.create(settings)
        st.session_state[_SESSION] = session
    session.redactor.use_secrets(settings.secret_values())
    return session


def selected_model() -> str:
    return st.session_state.get(_MODEL, DEMO_MODEL)


def select_model(name: str) -> None:
    st.session_state[_MODEL] = name
