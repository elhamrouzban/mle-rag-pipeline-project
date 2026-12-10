import pytest

from src.config import EVALUATION_DIR
from src.evaluation import load_cases
from src.input_guard import (
    MAX_QUESTION_CHARS,
    REPLY_BYE,
    REPLY_EMPTY,
    REPLY_GREETING,
    REPLY_THANKS,
    GuardStatus,
    check_question,
)


@pytest.mark.parametrize("raw", [None, "", "   ", "\n\t"])
def test_empty_input_gets_fixed_reply(raw):
    result = check_question(raw)
    assert result.status is GuardStatus.EMPTY
    assert result.reply == REPLY_EMPTY
    assert not result.should_continue


@pytest.mark.parametrize(
    ("raw", "reply"),
    [
        ("hi", REPLY_GREETING),
        ("Hello!", REPLY_GREETING),
        ("hey there", REPLY_GREETING),
        ("Good morning, how are you?", REPLY_GREETING),
        ("thanks", REPLY_THANKS),
        ("Thank you very much!", REPLY_THANKS),
        ("bye", REPLY_BYE),
    ],
)
def test_small_talk_does_not_reach_the_pipeline(raw, reply):
    result = check_question(raw)
    assert result.status is GuardStatus.SMALL_TALK
    assert result.reply == reply
    assert not result.should_continue


@pytest.mark.parametrize(
    "raw",
    ["MFA reset?", "429?", "Hi, how do I reset my password?", "Thanks, and what about refunds?"],
)
def test_short_or_greeting_prefixed_questions_still_continue(raw):
    result = check_question(raw)
    assert result.should_continue
    assert result.question == raw


def test_too_long_question_is_rejected():
    result = check_question("a " * MAX_QUESTION_CHARS)
    assert result.status is GuardStatus.TOO_LONG
    assert not result.should_continue


def test_whitespace_is_normalised():
    assert check_question("  How   do I\nreset MFA? ").question == "How do I reset MFA?"


@pytest.mark.parametrize(
    ("raw", "label", "secret"),
    [
        ("My email is anna.schmidt@example.com, refund?", "EMAIL", "anna.schmidt@example.com"),
        ("Call me on +49 151 23456789 please", "PHONE", "23456789"),
        ("My number is 0151 2345 6789", "PHONE", "2345 6789"),
        ("My IBAN is DE89370400440532013000", "IBAN", "DE89370400440532013000"),
        ("Card 4111 1111 1111 1111 was charged twice", "CARD", "4111"),
        ("My password is Sommer2026! and I am locked out", "PASSWORD", "Sommer2026!"),
        ("Using key sk-live-abcdefghijklmnop1234 I get 429", "API_KEY", "sk-live-abcdef"),
        ("Header Bearer abcdefghijklmnopqrstuvwxyz123456 fails", "TOKEN", "abcdefghijklmnopqrstuvwxyz"),
        ("Token eyJhbGciOiJIUzI1.eyJzdWIiOiIxMjM0.SflKxwRJSMeKKF2QT4f expired", "JWT", "eyJhbGci"),
        ("ghp_abcdefghijklmnopqrstuvwxyz0123 leaked", "API_KEY", "ghp_"),
        ("Value 9f8e7d6c5b4a39281706f5e4d3c2b1a0ffee99 in logs", "SECRET", "9f8e7d6c"),
    ],
)
def test_secrets_and_personal_data_are_redacted(raw, label, secret):
    result = check_question(raw)
    assert result.should_continue
    assert secret not in result.question
    assert f"[{label}]" in result.question
    assert label in result.redactions


def test_password_label_is_kept_for_context():
    assert check_question("my password is hunter22").question == "my password is [PASSWORD]"


def test_multiple_findings_are_all_reported_without_values():
    result = check_question("Email a@b.de or call +49 30 1234567, password: x1y2z3")
    assert sorted(result.redactions) == ["EMAIL", "PASSWORD", "PHONE"]
    assert all("@" not in r and "x1y2" not in r for r in result.redactions)


@pytest.mark.parametrize(
    "raw",
    [
        "What should my client do after receiving an HTTP 429 response?",
        "Is the limit 60 requests per minute?",
        "Do I have 30 calendar days to report it?",
        "Invoice 2026-00123 shows the wrong address",
        "Does a reset link expire after 20 minutes?",
        "Card ending 1234 was charged twice",
        "Order 0123 was cancelled",
    ],
)
def test_policy_numbers_are_not_redacted(raw):
    result = check_question(raw)
    assert result.question == raw
    assert result.redactions == []


@pytest.mark.parametrize("filename", ["calibration.json", "questions.json"])
def test_every_evaluation_question_passes_unchanged(filename):
    """Regression guard: the input guard must never alter or block real questions."""

    for case in load_cases(EVALUATION_DIR / filename):
        result = check_question(case.question)
        assert result.should_continue, case.id
        assert result.question == case.question, case.id
        assert result.redactions == [], case.id
