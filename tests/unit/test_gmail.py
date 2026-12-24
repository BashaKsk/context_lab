from types import SimpleNamespace as Fake

import pytest
from pydantic import SecretStr

from src.tools.gmail import (
    FULL_ACCESS,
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
    def __init__(self, scope=READ_ONLY, answers=None, tools=(SEARCH, READ)):
        self.scope, self.answers, self.deleted, self.ran, self.made = scope, answers or {}, [], [], []
        limits = Fake(tool_access_config=Fake(tools_available_for_execution=list(tools)))
        self.auth_configs = Fake(list=lambda **_: Fake(items=[]), create=self._create, get=lambda _: limits)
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


def reader(login=None, **options):
    mail = GmailReader(SecretStr("a-test-key-value"), "someone", login)
    mail.__dict__["_composio"] = FakeComposio(**options)
    return mail, mail.__dict__["_composio"]


def test_the_shared_login_is_limited_to_the_two_reading_tools():
    mail, composio = reader(scope=FULL_ACCESS)
    assert mail.connect()
    assert composio.made[0]["restrict_to_following_tools"] == [SEARCH, READ]


@pytest.mark.parametrize("tools", [(), (SEARCH, READ, "GMAIL_SEND_EMAIL")])
def test_a_shared_login_without_that_limit_is_refused(tools):
    mail, _ = reader(scope=FULL_ACCESS, tools=tools)
    with pytest.raises(TooMuchAccess):
        mail.connect()


@pytest.mark.parametrize(
    "scope", ["https://mail.google.com/", f"{READ_ONLY} https://www.googleapis.com/auth/gmail.modify", None]
)
def test_an_own_login_that_is_not_read_only_is_removed(scope):
    mail, composio = reader(login="ac_own", scope=scope)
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
