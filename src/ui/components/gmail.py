"""Connecting and disconnecting Gmail."""

from urllib.parse import urlsplit

import streamlit as st

from src.config.settings import Settings
from src.graphs.session import SessionContext
from src.tools.gmail import GmailReader, MailError, TooMuchAccess, gmail_user

_READER = "gmail_reader"  # while the user is signing in
_LINK = "gmail_link"
_ERROR = "gmail_error"


def gmail_connection(session: SessionContext, settings: Settings) -> None:
    if session.mail:
        st.caption(
            "Connected. ContextLab can only search and read. Emails it reads go through Composio to DeepSeek."
        )
        if st.button("Disconnect Gmail", icon=":material/link_off:"):
            _try(lambda: _disconnect(session))
    elif not settings.composio_api_key:
        st.caption("To ask about your email, add `COMPOSIO_API_KEY` to the `.env` file, then refresh.")
    elif urlsplit(st.context.url or "").hostname not in ("localhost", "127.0.0.1", "::1"):
        # The sign-in belongs to this computer, so another visitor would see the same inbox.
        st.caption("Gmail works only when ContextLab is opened on your own computer.")
    else:
        _sign_in(session, settings)
    if problem := st.session_state.pop(_ERROR, None):
        st.error(problem)


def _sign_in(session: SessionContext, settings: Settings) -> None:
    if link := st.session_state.get(_LINK):
        st.caption("Sign in on Google's page, then come back here. ContextLab never sees your password.")
        if not settings.gmail_login_id:
            st.caption(
                "Google will say this allows full access, also sending and deleting. That is what Composio's login "
                "asks for. ContextLab itself has no tool that does either."
            )
        st.link_button("1. Sign in with Google", link, icon=":material/open_in_new:")
        if st.button("2. I have signed in", icon=":material/check:"):
            _try(lambda: _finish(session, st.session_state[_READER]))
    else:
        st.caption("Lets the Email worker search and read your email. It cannot send, change or delete any.")
        if st.button("Connect Gmail", icon=":material/mail:"):
            _try(lambda: _start(session, settings))


def _start(session: SessionContext, settings: Settings) -> None:
    user = gmail_user(settings.model_folder.expanduser())
    reader = GmailReader(settings.composio_api_key, user, settings.gmail_login_id)
    if reader.connect():  # signed in earlier
        session.mail = reader
        return
    st.session_state[_LINK] = reader.sign_in_link()
    st.session_state[_READER] = reader


def _finish(session: SessionContext, reader: GmailReader) -> None:
    if not reader.connect():
        raise MailError("Google has not confirmed the sign-in yet. Finish it, then click again.")
    session.mail = reader
    _forget_link()


def _disconnect(session: SessionContext) -> None:
    session.mail.disconnect()
    session.mail = None


def _forget_link() -> None:
    for name in (_LINK, _READER):
        st.session_state.pop(name, None)


def _try(action) -> None:
    try:
        with st.spinner("Talking to Composio…"):
            action()
    except MailError as error:
        st.session_state[_ERROR] = str(error)
        if isinstance(error, TooMuchAccess):
            _forget_link()
    st.rerun()
