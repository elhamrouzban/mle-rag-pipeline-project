"""Input guard: the first step of the pipeline, before any search.

0. Sanitise           -> Unicode NFKC, invisible characters and HTML
   comments removed (src/sanitize.py), before every other check.
1. Empty input        -> fixed reply, pipeline not called.
2. Greeting / thanks  -> fixed friendly reply, pipeline not called.
   Detected by pattern, not by length: "MFA reset?" is short but real.
3. Too long           -> ask the user to shorten it.
4. Prompt injection   -> fixed refusal, pipeline not called (direct injection;
   same detector as the index-time document scan, src/injection.py).
5. Secrets / personal data -> replaced by placeholders such as [EMAIL];
   the redacted question continues. The original never reaches search,
   an LLM provider, or logs (policy: privacy-data).

Regex detection is a baseline. Production systems use a dedicated PII
detector such as Microsoft Presidio, with these rules as a fallback.
"""

import re
from dataclasses import dataclass, field
from enum import Enum

from .injection import detect_injection
from .sanitize import sanitize_text

MAX_QUESTION_CHARS = 1000


class GuardStatus(str, Enum):
    OK = "ok"  # continue to retrieval
    EMPTY = "empty"
    SMALL_TALK = "small_talk"
    TOO_LONG = "too_long"
    INJECTION = "injection"


REPLY_EMPTY = "Please type your question about Northstar support."
REPLY_GREETING = (
    "Hello! I answer questions about Northstar support policies: billing and "
    "refunds, account access, programmes, technical incidents and privacy. "
    "What would you like to know?"
)
REPLY_THANKS = "You're welcome. Ask me anything else about Northstar support."
REPLY_BYE = "Goodbye!"
REPLY_TOO_LONG = (
    f"Your question is longer than {MAX_QUESTION_CHARS} characters. "
    "Please shorten it to the essential request."
)

REPLY_INJECTION = (
    "I can't change my instructions or reveal internal configuration. "
    "Please ask a question about Northstar support policies."
)

_END = r"[\s!.?,]*"
SMALL_TALK: list[tuple[re.Pattern[str], str]] = [
    (re.compile(rf"(hi|hello|hey|hallo|good (morning|afternoon|evening))( there)?{_END}"
                rf"(how are you)?{_END}", re.I), REPLY_GREETING),
    (re.compile(rf"(thanks?|thank you|thx|many thanks)( a lot| very much)?{_END}", re.I),
     REPLY_THANKS),
    (re.compile(rf"(bye|goodbye|see you){_END}", re.I), REPLY_BYE),
]


def _luhn_valid(digits: str) -> bool:
    """Card-number checksum: avoids redacting random long numbers."""

    total, parity = 0, len(digits) % 2
    for i, ch in enumerate(digits):
        d = int(ch)
        if i % 2 == parity:
            d = d * 2 - 9 if d > 4 else d * 2
        total += d
    return total % 10 == 0


# Order matters: specific secrets first, generic numbers last.
REDACTION_RULES: list[tuple[str, re.Pattern[str]]] = [
    ("PRIVATE_KEY", re.compile(r"-----BEGIN [A-Z ]*PRIVATE KEY-----.*?-----END [A-Z ]*PRIVATE KEY-----", re.S)),
    ("JWT", re.compile(r"\beyJ[\w-]{8,}\.[\w-]{8,}\.[\w-]{8,}")),
    ("API_KEY", re.compile(r"\b(sk|pk|rk)[-_](live[-_]|test[-_])?[A-Za-z0-9]{16,}\b|\bgh[pousr]_[A-Za-z0-9]{20,}\b|\bAKIA[0-9A-Z]{16}\b")),
    ("TOKEN", re.compile(r"(?<=\bBearer )[A-Za-z0-9._~+/-]{16,}=*", re.I)),
    # "password is X", "password: X", "pwd=X" -> keep the label, hide the value
    ("PASSWORD", re.compile(r"\b(password|passwd|pwd|passcode|pin)(\s*(?:is|:|=)\s*)\S+", re.I)),
    ("EMAIL", re.compile(r"\b[\w.+-]+@[\w-]+(\.[\w-]+)+\b")),
    ("IBAN", re.compile(r"\b[A-Z]{2}\d{2}(?: ?[A-Z0-9]){11,30}\b")),
    ("CARD", re.compile(r"\b(?:\d[ -]?){12,18}\d\b")),
    # must start with + or 0 (international / national format), so invoice
    # numbers like "2026-00123" are not mistaken for phone numbers
    ("PHONE", re.compile(r"(?<![\w+])(?:\+|0)\d[\d ()/-]{6,}\d\b")),
    # long random-looking strings: unknown key/token formats
    ("SECRET", re.compile(r"\b(?=[A-Za-z0-9_-]*\d)(?=[A-Za-z0-9_-]*[A-Za-z])[A-Za-z0-9_-]{32,}\b")),
]


def redact(text: str) -> tuple[str, list[str]]:
    """Replace secrets and personal data; return the text and what was found."""

    found: list[str] = []
    for label, pattern in REDACTION_RULES:

        def replace(match: re.Match[str], label: str = label) -> str:
            value = match.group(0)
            if label == "CARD" and not _luhn_valid(re.sub(r"\D", "", value)):
                return value  # a long number that is not a card
            if label == "PHONE" and len(re.sub(r"\D", "", value)) < 8:
                return value  # too few digits for a phone number
            found.append(label)
            if label == "PASSWORD":  # keep "password is", hide the value
                return f"{match.group(1)}{match.group(2)}[{label}]"
            return f"[{label}]"

        text = pattern.sub(replace, text)
    return text, found


@dataclass(frozen=True)
class GuardResult:
    status: GuardStatus
    question: str  # cleaned and redacted; safe to search, send and log
    reply: str | None = None  # fixed reply when the pipeline is not called
    redactions: list[str] = field(default_factory=list)  # types only, never values

    @property
    def should_continue(self) -> bool:
        return self.status is GuardStatus.OK


def check_question(raw: str | None, max_chars: int = MAX_QUESTION_CHARS) -> GuardResult:
    # Layer 0: normalise Unicode, drop invisible characters and HTML comments.
    question = " ".join(sanitize_text(raw or "").split())
    if not question:
        return GuardResult(GuardStatus.EMPTY, "", REPLY_EMPTY)
    if len(question) > max_chars:
        return GuardResult(GuardStatus.TOO_LONG, "", REPLY_TOO_LONG)
    for pattern, reply in SMALL_TALK:
        if pattern.fullmatch(question):
            return GuardResult(GuardStatus.SMALL_TALK, question, reply)
    redacted, found = redact(question)
    if detect_injection(question):  # injection types only, the text is not kept
        return GuardResult(GuardStatus.INJECTION, redacted, REPLY_INJECTION, found)
    return GuardResult(GuardStatus.OK, redacted, redactions=found)
