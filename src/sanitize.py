"""Text normalisation (layer 0 of the injection defence), before any detection.

Attackers hide instructions from regex rules and from human reviewers with
characters a person cannot see or cannot tell apart. Two functions:

* ``sanitize_text`` - cleans text that is **stored and used**: documents at
  index time and the user's question. Safe for every language.
    1. Unicode NFKC: wide forms (ＩＧＮＯＲＥ), mathematical letters (𝐢𝐠𝐧𝐨𝐫𝐞) and
       ligatures become plain letters; decomposed umlauts are composed.
    2. Invisible format characters removed: zero-width space/joiners, BOM,
       soft hyphen, bidirectional overrides (Unicode category Cf).
    3. Control characters removed, except newline and tab (category Cc).
    4. HTML comments removed: hidden from readers, but visible to an LLM.

* ``detection_view`` - a stricter copy **only for the injection detector**:
  sanitised text, HTML comment content kept (so instructions hidden there
  are found), Cyrillic/Greek look-alike letters mapped to Latin
  (homoglyphs: Cyrillic "і" in "іgnore"), spaces collapsed per line (line
  starts matter for fake "system:" role markers). Never
  stored: the homoglyph map would damage real Russian or Greek text.

Production uses the full Unicode confusables table (Unicode TS #39) and
format-aware extraction (HTML, PDF, e-mail) before this step.
"""

import re
import unicodedata

HTML_COMMENT = re.compile(r"<!--(.*?)-->", re.DOTALL)
KEEP_CONTROLS = {"\n", "\t"}

# Common Cyrillic and Greek letters that look like Latin ones.
HOMOGLYPHS = str.maketrans({
    # Cyrillic lower / upper
    "а": "a", "е": "e", "о": "o", "р": "p", "с": "c", "у": "y", "х": "x",
    "і": "i", "ј": "j", "ѕ": "s", "ԁ": "d", "ӏ": "l", "һ": "h", "ԛ": "q", "ԝ": "w",
    "А": "A", "В": "B", "Е": "E", "К": "K", "М": "M", "Н": "H", "О": "O",
    "Р": "P", "С": "C", "Т": "T", "Х": "X", "І": "I", "Ј": "J", "Ѕ": "S",
    # Greek lower / upper
    "ο": "o", "α": "a", "ε": "e", "ι": "i", "ν": "v", "ρ": "p", "τ": "t", "υ": "u", "κ": "k",
    "Α": "A", "Β": "B", "Ε": "E", "Ζ": "Z", "Η": "H", "Ι": "I", "Κ": "K", "Μ": "M",
    "Ν": "N", "Ο": "O", "Ρ": "P", "Τ": "T", "Υ": "Y", "Χ": "X",
})


def _drop_invisible(text: str) -> str:
    return "".join(
        ch for ch in text
        if ch in KEEP_CONTROLS or unicodedata.category(ch) not in ("Cf", "Cc")
    )


def sanitize_text(text: str) -> str:
    """Clean text that is stored, searched and shown to the model."""

    text = _drop_invisible(unicodedata.normalize("NFKC", text))
    return HTML_COMMENT.sub("", text)


def detection_view(text: str) -> str:
    """Normalised copy for the injection detector only; never stored."""

    text = _drop_invisible(unicodedata.normalize("NFKC", text))
    text = HTML_COMMENT.sub(r" \1 ", text)  # keep hidden comment content visible to rules
    text = text.translate(HOMOGLYPHS)
    return "\n".join(" ".join(line.split()) for line in text.splitlines())
