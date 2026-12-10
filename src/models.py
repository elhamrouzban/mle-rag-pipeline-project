"""Data records shared by ingestion, storage and retrieval."""

from dataclasses import asdict, dataclass


@dataclass(frozen=True)
class Parent:
    """A section: the text under one heading. Stored once in SQLite."""

    parent_id: str  # e.g. "billing-refunds-s0"
    document_id: str  # citation ID, e.g. "billing-refunds"
    title: str
    heading_path: str  # "A > B" when headings are nested
    section_index: int
    text: str  # all clean paragraphs of the section (injection paragraphs removed)
    source_path: str
    quarantined_paragraphs: int = 0  # paragraphs removed by the injection scan


@dataclass(frozen=True)
class Child:
    """A paragraph (or one part of a long paragraph). Embedded and searched."""

    chunk_id: str  # e.g. "billing-refunds-s0-p0-0"
    document_id: str
    title: str
    heading_path: str
    parent_id: str
    paragraph_index: int  # position inside the section
    part: int  # 0-based part of a split paragraph
    parts_total: int
    chunk_index: int  # position in the whole document
    text: str
    source_path: str
    injection_detected: bool = False  # set by the index-time scan; never used as evidence

    @property
    def embedding_text(self) -> str:
        """Heading + paragraph, so every chunk carries its topic."""

        return f"{self.heading_path}\n{self.text}"

    def payload(self) -> dict:
        """Metadata stored next to the vector in Qdrant."""

        return asdict(self)


@dataclass(frozen=True)
class SearchHit:
    """One retrieved child.

    ``score`` ranks the hits of one search mode (cosine for dense, BM25 for
    keyword, RRF for hybrid); it is not comparable across modes.
    ``cosine`` is always the semantic similarity (bi-encoder).
    ``rerank_score`` is the cross-encoder relevance (0-1) after step 4.
    """

    child: Child
    score: float
    cosine: float | None = None
    rerank_score: float | None = None


@dataclass(frozen=True)
class RetrievedParent:
    """A parent section returned to the generator, with the evidence that found it."""

    parent: Parent
    best_score: float  # highest cosine similarity among its retrieved children
    matched_chunk_ids: tuple[str, ...]
