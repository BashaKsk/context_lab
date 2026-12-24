import pytest

from src.events.redaction import CREDENTIAL, PII, SECRET, Redactor

# Built from pieces, so secret scanners do not flag this file.
FAKE_CREDENTIALS = [
    "sk-" + "ant-" + "a1B2" * 8,
    "ghp" + "_" + "a1B2" * 9,
    "AKIA" + "ABCDEFGH12345678",
    "xoxb" + "-1234567890-abcdef",
]


@pytest.mark.parametrize("credential", FAKE_CREDENTIALS)
def test_known_credential_formats_are_hidden(credential):
    result = Redactor().text(f"use {credential} here")
    assert credential not in result
    assert CREDENTIAL in result


@pytest.mark.parametrize(
    "text, hidden",
    [
        ("password = hunter2hunter2", "hunter2hunter2"),
        ('{"api_key": "abcdef123456"}', "abcdef123456"),
        ("Authorization: Bearer abcdef1234567890", "abcdef1234567890"),
        ("postgres://user:topsecret@host/db", "topsecret"),
    ],
)
def test_labelled_credentials_are_hidden(text, hidden):
    assert hidden not in Redactor().text(text)


def test_configured_secret_is_hidden_even_without_a_known_format():
    assert Redactor(["plain-looking-value"]).text("x plain-looking-value y") == f"x {SECRET} y"


def test_personal_data_is_hidden_unless_switched_off():
    text = "mail test.user@example.com, card 4242 4242 4242 4242"
    assert Redactor().text(text) == f"mail {PII}, card {PII}"
    assert Redactor(redact_pii=False).text(text) == text


@pytest.mark.parametrize(
    "text", ["order 1234567890123456", "version 1.2.3", "2026-12-24 20:35:14", "tokens: 128000"]
)
def test_ordinary_numbers_are_kept(text):
    assert Redactor().text(text) == text


def test_secrets_can_be_added_later():
    redactor = Redactor()
    redactor.use_secrets(["added-afterwards"])
    assert redactor.text("added-afterwards") == SECRET
