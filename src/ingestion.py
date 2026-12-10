"""Load Markdown policies and split them into parents (sections) and children.

Structure-aware chunking, three levels:

    document -> section (text under one heading) -> paragraph -> sentence parts

* Parent = section. Stored once, given to the generator.
* Child  = paragraph. Embedded and searched.
* A paragraph whose heading + text exceeds ``max_tokens`` is split at sentence
  boundaries into parts with a one-sentence overlap. Sentences are never cut.

Index-time safety scan: every paragraph is checked for prompt injection.
A flagged paragraph stays in the index as a child marked
``injection_detected=True`` (so a search hit can be blocked and logged), but
it is left out of its parent's text, so parent expansion can never bring the
injected text back to the generator.
"""

import re
import warnings
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path

from .config import PROJECT_ROOT
from .injection import detect_injection
from .sanitize import sanitize_text
from .models import Child, Parent

TokenCounter = Callable[[str], int]

HEADING = re.compile(r"^(#{1,6})\s+(.+?)\s*$")
# Split after . ! ? when the next sentence starts with a capital, digit or quote.
SENTENCE_END = re.compile(r"(?<=[.!?])\s+(?=[A-Z0-9`\"'(])")


def word_count(text: str) -> int:
    """Fallback token counter; real runs use the embedding model's tokenizer."""

    return len(text.split())


@dataclass(frozen=True)
class Document:
    document_id: str
    title: str
    text: str
    source_path: str


def load_documents(source_dir: Path) -> list[Document]:
    """Read every Markdown file; the file name becomes the citation ID."""

    documents = []
    for path in sorted(source_dir.glob("*.md")):
        # Layer 0: normalise Unicode, drop invisible characters and HTML comments.
        text = sanitize_text(path.read_text(encoding="utf-8")).strip()
        first = text.splitlines()[0] if text else ""
        match = HEADING.match(first)
        if not match or len(match.group(1)) != 1:
            raise ValueError(f"{path.name}: expected a '# Title' on the first line")
        documents.append(
            Document(
                document_id=path.stem,
                title=match.group(2),
                text=text,
                source_path=_relative(path),
            )
        )
    if not documents:
        raise ValueError(f"No Markdown documents found in {source_dir}")
    return documents


def _relative(path: Path) -> str:
    """Path relative to the project root, independent of the working directory."""

    try:
        return str(path.resolve().relative_to(PROJECT_ROOT))
    except ValueError:  # file outside the project (e.g. test temp folder)
        return str(path)


def split_sections(text: str) -> list[tuple[str, list[str]]]:
    """Return (heading_path, paragraphs) for every heading that has body text."""

    sections: list[tuple[str, list[str]]] = []
    stack: list[tuple[int, str]] = []  # (level, heading) of the current path
    body: list[str] = []

    def flush() -> None:
        paragraphs = [
            " ".join(block.split())
            for block in re.split(r"\n\s*\n", "\n".join(body))
            if block.strip()
        ]
        if paragraphs and stack:
            sections.append((" > ".join(h for _, h in stack), paragraphs))
        body.clear()

    for line in text.splitlines():
        match = HEADING.match(line)
        if match:
            flush()
            level = len(match.group(1))
            while stack and stack[-1][0] >= level:
                stack.pop()
            stack.append((level, match.group(2)))
        else:
            body.append(line)
    flush()
    return sections


def split_sentences(paragraph: str) -> list[str]:
    return [s for s in SENTENCE_END.split(paragraph) if s.strip()]


def split_long_paragraph(
    heading: str, paragraph: str, max_tokens: int, count_tokens: TokenCounter
) -> list[str]:
    """Split at sentence boundaries; consecutive parts share one sentence."""

    if count_tokens(f"{heading}\n{paragraph}") <= max_tokens:
        return [paragraph]

    sentences = split_sentences(paragraph)
    parts: list[list[str]] = []
    current: list[str] = []
    for sentence in sentences:
        candidate = current + [sentence]
        if current and count_tokens(f"{heading}\n{' '.join(candidate)}") > max_tokens:
            parts.append(current)
            overlap = current[-1:]
            # Keep the overlap only if it still leaves room for the new sentence.
            fits = count_tokens(f"{heading}\n{' '.join(overlap + [sentence])}") <= max_tokens
            current = overlap + [sentence] if fits else [sentence]
        else:
            current = candidate
        if len(current) == 1 and count_tokens(f"{heading}\n{sentence}") > max_tokens:
            warnings.warn(
                f"A single sentence exceeds {max_tokens} tokens and is kept whole; "
                "the embedding model will truncate it.",
                stacklevel=2,
            )
    if current:
        parts.append(current)
    return [" ".join(part) for part in parts]


def chunk_document(
    document: Document, max_tokens: int, count_tokens: TokenCounter = word_count
) -> tuple[list[Parent], list[Child]]:
    """Build the parents (sections) and children (paragraph parts) of one document."""

    parents: list[Parent] = []
    children: list[Child] = []
    chunk_index = 0
    for s_idx, (heading_path, paragraphs) in enumerate(split_sections(document.text)):
        parent_id = f"{document.document_id}-s{s_idx}"
        flagged = [bool(detect_injection(p)) for p in paragraphs]
        parents.append(
            Parent(
                parent_id=parent_id,
                document_id=document.document_id,
                title=document.title,
                heading_path=heading_path,
                section_index=s_idx,
                text="\n\n".join(p for p, bad in zip(paragraphs, flagged) if not bad),
                source_path=document.source_path,
                quarantined_paragraphs=sum(flagged),
            )
        )
        for p_idx, paragraph in enumerate(paragraphs):
            parts = split_long_paragraph(heading_path, paragraph, max_tokens, count_tokens)
            for part_idx, part_text in enumerate(parts):
                children.append(
                    Child(
                        chunk_id=f"{parent_id}-p{p_idx}-{part_idx}",
                        document_id=document.document_id,
                        title=document.title,
                        heading_path=heading_path,
                        parent_id=parent_id,
                        paragraph_index=p_idx,
                        part=part_idx,
                        parts_total=len(parts),
                        chunk_index=chunk_index,
                        text=part_text,
                        source_path=document.source_path,
                        injection_detected=flagged[p_idx],
                    )
                )
                chunk_index += 1
    return parents, children


def chunk_corpus(
    documents: list[Document], max_tokens: int, count_tokens: TokenCounter = word_count
) -> tuple[list[Parent], list[Child]]:
    parents: list[Parent] = []
    children: list[Child] = []
    for document in documents:
        p, c = chunk_document(document, max_tokens, count_tokens)
        parents.extend(p)
        children.extend(c)
    if len({c.chunk_id for c in children}) != len(children):
        raise ValueError("Duplicate chunk IDs")
    return parents, children
