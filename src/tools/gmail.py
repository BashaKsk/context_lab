"""Reads the user's Gmail through Composio. There is nothing here that can send, change or delete email.

Composio's shared Google login is approved for full mailbox access only, so with it the limit to reading is kept
by this file and by Composio. With the user's own login, Google keeps it too.
"""

import base64
import json
import re
from collections.abc import Callable, Iterator
from dataclasses import dataclass
from functools import cached_property
from html import unescape
from pathlib import Path
from typing import Any
from uuid import uuid4

from pydantic import SecretStr

READ_ONLY = "https://www.googleapis.com/auth/gmail.readonly"
FULL_ACCESS = "https://mail.google.com/"  # the only Gmail permission of Composio's shared login
SEARCH, READ = "GMAIL_FETCH_EMAILS", "GMAIL_FETCH_MESSAGE_BY_MESSAGE_ID"
LOGIN_NAME = "contextlab-gmail"
PREVIEW_CHARACTERS = 500
EMAIL_CHARACTERS = 20_000
_PAGE = "https://mail.google.com/mail/u/0/#all/"


class MailError(Exception):
    """The message is safe to show and never contains the key."""


class TooMuchAccess(MailError):
    """The login allows more than it should, or does not say what it allows."""


@dataclass(frozen=True)
class Email:
    id: str
    subject: str
    sender: str
    date: str
    text: str

    @property
    def label(self) -> str:
        return f"{self.subject} ({', '.join(part for part in (self.sender, self.date) if part)})"

    @property
    def url(self) -> str:
        return _PAGE + self.id


def email_id(url: str | None) -> str | None:
    return url.removeprefix(_PAGE) if url and url.startswith(_PAGE) else None


def gmail_user(folder: Path) -> str:
    """A random name for this computer, so the sign-in still works after a restart."""
    file = folder / "gmail_user"
    if not file.exists():
        folder.mkdir(parents=True, exist_ok=True)
        file.write_text(f"contextlab-{uuid4().hex}")
    return file.read_text().strip()


class GmailReader:
    def __init__(self, key: SecretStr, user: str, login_id: str | None = None) -> None:
        self._key = key
        self._user = user
        self._login_id = login_id  # the user's own login setup at Composio, if they made one
        self._is_own_login = login_id is not None
        self._account: str | None = None

    @cached_property
    def _composio(self):
        from composio import Composio  # slow to import, and only needed once Gmail is used

        return Composio(api_key=self._key.get_secret_value(), allow_tracking=False, timeout=30, max_retries=1)

    def _call(self, work: Callable[[Any], Any]) -> Any:
        from composio.core.models.base import allow_tracking

        try:
            client = self._composio
            allow_tracking.set(False)  # Composio keeps this per thread, and each question has its own
            return work(client)
        except MailError:
            raise
        except Exception as error:  # the package raises many kinds, and their text can hold request details
            status = getattr(error, "status_code", None)
            if status in (401, 403):
                raise MailError(
                    "Composio rejected the key. Check COMPOSIO_API_KEY in the .env file."
                ) from None
            raise MailError(
                f"Composio did not answer as expected ({status or type(error).__name__})."
            ) from None

    # Signing in

    def connect(self) -> bool:
        """True when the user has signed in. Their own login must be read-only at Google as well."""
        login = self._login()
        found = self._call(
            lambda client: (
                client.connected_accounts.list(
                    user_ids=[self._user], auth_config_ids=[login], statuses=["ACTIVE"]
                ).items
            )
        )
        if not found:
            return False
        account = found[0].id
        if self._is_own_login and not self._google_allows_only_reading(account):
            self._remove(account)
            raise TooMuchAccess(
                "Google did not confirm a read-only sign-in, so ContextLab removed it again. "
                "Give your own Google login only the gmail.readonly permission."
            )
        self._account = account
        return True

    def _google_allows_only_reading(self, account: str) -> bool:
        details = self._call(lambda client: client.connected_accounts.get(account).model_dump())
        granted = set(_scopes(details))
        return READ_ONLY in granted and not any(_can_change_mail(scope) for scope in granted)

    def sign_in_link(self) -> str:
        login = self._login()
        link = self._call(lambda client: client.connected_accounts.link(self._user, login).redirect_url)
        if not link or not link.startswith("https://"):
            raise MailError("Composio did not give a sign-in link. Try again.")
        return link

    def disconnect(self) -> None:
        if self._account:
            self._remove(self._account)
            self._account = None

    def _remove(self, account: str) -> None:
        self._call(lambda client: client.connected_accounts.delete(account, revoke_on_delete=True))

    def _login(self) -> str:
        """The login setup at Composio. Made the first time, and limited there to the two reading tools."""
        if self._login_id is None:
            setups = self._call(
                lambda client: client.auth_configs.list(toolkit_slug="gmail", search=LOGIN_NAME).items
            )
            known = next((item.id for item in setups if item.name == LOGIN_NAME), None)
            login = known or self._call(
                lambda client: (
                    client.auth_configs.create(
                        "gmail",
                        {
                            "type": "use_composio_managed_auth",
                            "name": LOGIN_NAME,
                            "credentials": {"scopes": FULL_ACCESS},  # and not the contacts it would add
                            "restrict_to_following_tools": [SEARCH, READ],
                        },
                    ).id
                )
            )
            limits = self._call(lambda client: client.auth_configs.get(login).tool_access_config)
            if set(limits.tools_available_for_execution or ()) != {SEARCH, READ}:
                raise TooMuchAccess(
                    "Composio did not limit this login to reading, so ContextLab does not use it."
                )
            self._login_id = login
        return self._login_id

    # Reading

    def search(self, query: str, limit: int = 8) -> list[Email]:
        data = self._run(
            SEARCH, {"query": query[:400], "max_results": limit, "verbose": True, "include_payload": False}
        )
        emails = [_email(item) for item in data.get("messages") or [] if isinstance(item, dict)]
        return [email for email in emails if email.id][:limit]

    def read(self, message_id: str) -> Email:
        data = self._run(READ, {"message_id": message_id, "format": "full"})
        message = data.get("message")
        return _email(message if isinstance(message, dict) else data)

    def _run(self, tool: str, arguments: dict[str, Any]) -> dict[str, Any]:
        if not self._account:
            raise MailError("Gmail is not connected.")
        answer = self._call(
            lambda client: client.tools.execute(
                tool,
                {"user_id": "me", **arguments},
                user_id=self._user,
                connected_account_id=self._account,
                dangerously_skip_version_check=True,  # use the newest version of the tool
            )
        )
        if not answer.get("successful"):
            raise MailError("Gmail could not do that. If it keeps happening, disconnect and sign in again.")
        data = answer.get("data")
        if isinstance(data, str):
            try:
                data = json.loads(data)
            except ValueError:
                data = None
        if not isinstance(data, dict):
            raise MailError("Gmail's reply could not be read.")
        return data


def _scopes(value: Any) -> Iterator[str]:
    """Every permission named in Composio's record of a sign-in."""
    if isinstance(value, dict):
        for name, item in value.items():
            if name in ("auth_config", "toolkit"):
                continue  # what was asked for, not what Google allowed
            if name in ("scope", "scopes") and item:
                yield from re.split(r"[\s,]+", item) if isinstance(item, str) else map(str, item)
            else:
                yield from _scopes(item)
    elif isinstance(value, list):
        for item in value:
            yield from _scopes(item)


def _can_change_mail(scope: str) -> bool:
    return "mail.google.com" in scope or ("/auth/gmail." in scope and scope != READ_ONLY)


# Composio does not document the names of these fields, so the likely ones are tried in turn.


def _email(message: dict[str, Any]) -> Email:
    headers = {
        str(item.get("name", "")).lower(): str(item.get("value", ""))
        for item in (message.get("payload") or {}).get("headers") or []
    }

    def first(*names: str) -> str:
        return next((str(message[name]) for name in names if message.get(name)), "")

    return Email(
        id=first("messageId", "message_id", "id"),
        subject=first("subject") or headers.get("subject") or "No subject",
        sender=first("sender", "from") or headers.get("from", ""),
        date=first("messageTimestamp", "message_timestamp", "date") or headers.get("date", ""),
        text=_text(message),
    )


def _text(message: dict[str, Any]) -> str:
    text = message.get("messageText") or message.get("message_text") or _body(message.get("payload") or {})
    if not text:
        preview = message.get("preview") or message.get("snippet") or ""
        text = preview.get("body", "") if isinstance(preview, dict) else preview
    text = str(text)
    if re.search(r"</\w+>|<br", text):
        text = re.sub(r"(?is)<(style|script|head)\b.*?</\1>", " ", text)
        text = unescape(re.sub(r"<[^>]+>", " ", text))
    return re.sub(r"\n\s*\n+", "\n\n", re.sub(r"[ \t\r\xa0\u200b-\u200f]+", " ", text)).strip()


def _body(part: dict[str, Any]) -> str:
    """Gmail's own format: nested parts, with the text in base64. Plain text is preferred over HTML."""
    found: dict[str, str] = {}

    def walk(part: dict[str, Any]) -> None:
        data = (part.get("body") or {}).get("data")
        kind = str(part.get("mimeType", ""))
        if data and kind.startswith("text/") and kind not in found:
            raw = base64.urlsafe_b64decode(data + "=" * (-len(data) % 4))
            found[kind] = raw.decode("utf-8", errors="replace")
        for child in part.get("parts") or []:
            walk(child)

    try:
        walk(part)
    except ValueError:
        return ""
    return found.get("text/plain") or found.get("text/html") or ""
