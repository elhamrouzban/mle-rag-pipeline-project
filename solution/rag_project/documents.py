"""Document loading and paragraph-aware chunk construction."""

from pathlib import Path

from .models import Chunk, Document


def load_documents(source_dir: Path) -> list[Document]:
    """Load Markdown documents and derive stable citation IDs from filenames."""

    documents: list[Document] = []
    for path in sorted(source_dir.glob("*.md")):
        raw_text = path.read_text(encoding="utf-8").strip()
        lines = raw_text.splitlines()
        title = lines[0].removeprefix("# ").strip()
        body = "\n".join(lines[1:]).strip()
        documents.append(
            Document(document_id=path.stem, title=title, text=body, path=path)
        )
    if not documents:
        raise ValueError(f"No Markdown documents found in {source_dir}")
    return documents


def _window_text(text: str, max_words: int, overlap_words: int) -> list[str]:
    """Split an overlong paragraph while retaining context near boundaries."""

    words = text.split()
    if len(words) <= max_words:
        return [text]
    step = max_words - overlap_words
    if step <= 0:
        raise ValueError("overlap_words must be smaller than max_words")
    return [
        " ".join(words[start : start + max_words])
        for start in range(0, len(words), step)
        if words[start : start + max_words]
    ]


def chunk_documents(
    documents: list[Document], max_words: int = 90, overlap_words: int = 15
) -> list[Chunk]:
    """Create citable chunks while keeping short policy paragraphs intact."""

    chunks: list[Chunk] = []
    for document in documents:
        paragraphs = [
            paragraph.replace("\n", " ").strip()
            for paragraph in document.text.split("\n\n")
            if paragraph.strip()
        ]
        position = 0
        for paragraph in paragraphs:
            for passage in _window_text(paragraph, max_words, overlap_words):
                chunks.append(
                    Chunk(
                        chunk_id=f"{document.document_id}-{position}",
                        document_id=document.document_id,
                        title=document.title,
                        text=passage,
                        position=position,
                    )
                )
                position += 1
    return chunks
