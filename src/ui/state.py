"""The one place where pages reach session state."""

from pathlib import Path

import streamlit as st

from src.config.models import DEMO_MODEL, ModelConfigError, missing_key
from src.config.settings import Settings, configure_tracing
from src.graphs.session import SessionContext
from src.rag.models import LocalModels

_SESSION = "contextlab_session"
_MODEL = "contextlab_model"


def get_settings() -> Settings:
    """Read on every rerun, so a key added to .env works after a refresh."""
    settings = Settings()
    configure_tracing(settings)
    return settings


@st.cache_resource
def _local_models(folder: Path) -> LocalModels:
    return LocalModels(folder)


def get_local_models(settings: Settings) -> LocalModels:
    """One copy for all sessions: the weights are large and never change."""
    return _local_models(settings.model_folder.expanduser())


def get_session(settings: Settings) -> SessionContext:
    session = st.session_state.get(_SESSION)
    # After a code change in dev mode the stored object belongs to the old class, so start fresh.
    if type(session) is not SessionContext:
        session = SessionContext.create(settings, get_local_models(settings))
        st.session_state[_SESSION] = session
    session.redactor.use_secrets(settings.secret_values())
    return session


def selected_model(settings: Settings) -> str:
    """Until someone picks: the real model if its key is set, otherwise the demo."""
    if _MODEL in st.session_state:
        return st.session_state[_MODEL]
    try:
        return DEMO_MODEL if missing_key(settings.main_model, settings) else settings.main_model
    except ModelConfigError:
        return DEMO_MODEL


def select_model(name: str) -> None:
    st.session_state[_MODEL] = name
