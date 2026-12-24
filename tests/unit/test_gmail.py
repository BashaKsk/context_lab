from types import SimpleNamespace as Fake

import pytest
from pydantic import SecretStr

from src.tools.gmail import (
    READ,
    READ_ONLY,
    SEARCH,
    GmailReader,
    MailError,
    TooMuchAccess,
    email_id,
    gmail_user,
)


class FakeComposio:
    def __init__(self, scope=READ_ONLY, answers=None):
        self.scope, self.answers, self.deleted, self.ran, self.made = scope, answers or {}, [], [], []
        self.auth_configs = Fake(list=lambda **_: Fake(items=[]), create=self._create)
        self.connected_accounts = Fake(
            list=lambda **_: Fake(items=[Fake(id="ca_1")]),
            get=lambda _: Fake(model_dump=lambda: {"state": {"val": {"scope": self.scope}}}),
            delete=lambda account, revoke_on_delete: self.deleted.append((account, revoke_on_delete)),
        )
        self.tools = Fake(execute=self._execute)

    def _create(self, toolkit, options):
        self.made.append(options)
        return Fake(id="ac_1")

    def _execute(self, tool, arguments, **_):
        self.ran.append(tool)
        return {"successful": True, "data": self.answers[tool]}


def reader(**options):
    mail = GmailReader(SecretStr("a-test-key-value"), "someone")
    mail.__dict__["_composio"] = FakeComposio(**options)
    return mail, mail.__dict__["_composio"]


def test_it_asks_google_for_reading_only():
    mail, composio = reader()
    assert mail.connect()
    assert composio.made[0]["credentials"] == {"scopes": READ_ONLY}


@pytest.mark.parametrize(
    "scope", ["https://mail.google.com/", f"{READ_ONLY} https://www.googleapis.com/auth/gmail.modify", None]
)
def test_a_sign_in_that_is_not_read_only_is_removed(scope):
    mail, composio = reader(scope=scope)
    with pytest.raises(TooMuchAccess):
        mail.connect()
    assert composio.deleted == [("ca_1", True)]
    with pytest.raises(MailError):
        mail.search("anything")


def test_emails_are_found_and_read():
    short = {"messageId": "m1", "subject": "Invoice", "sender": "anna@example.com", "messageText": "Hello"}
    full = {"id": "m1", "payload": {
        "headers": [{"name": "Subject", "value": "Invoice"}],
        "parts": [{"mimeType": "text/plain", "body": {"data": "SGVsbG8gYWdhaW4"}}],
    }}  # fmt: skip
    mail, composio = reader(answers={SEARCH: {"messages": [short]}, READ: full})
    mail.connect()
    found = mail.search("invoice")[0]
    assert (found.subject, found.text, email_id(found.url)) == ("Invoice", "Hello", "m1")
    assert mail.read("m1").text == "Hello again"
    assert composio.ran == [SEARCH, READ]


def test_the_name_of_this_computer_stays_the_same(tmp_path):
    assert gmail_user(tmp_path) == gmail_user(tmp_path)
