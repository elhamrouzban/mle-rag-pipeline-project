"""Build the full index from the source documents: chunks -> Qdrant + SQLite."""

from dataclasses import dataclass
from pathlib import Path

from .config import CHUNK_MAX_TOKENS, KNOWLEDGE_BASE_DIR
from .embeddings import Embedder
from .ingestion import chunk_corpus, load_documents
from .models import Child, Parent
from .parent_store import ParentStore
from .retrieval import ChildIndex, Retriever


@dataclass
class BuiltIndex:
    retriever: Retriever
    parents: list[Parent]
    children: list[Child]

    def close(self) -> None:
        self.retriever.index.close()
        self.retriever.parents.close()


def open_index(embedder: Embedder, qdrant_path: Path, parent_db_path: Path) -> Retriever:
    """Open an index built earlier by ``build_index`` (no re-chunking, no re-embedding).

    The query must be embedded with the same model as the stored chunks.
    """

    if not qdrant_path.exists() or not parent_db_path.exists():
        raise FileNotFoundError("No index found. Run: uv run python -m src index")
    index = ChildIndex(embedder.dimension, qdrant_path)
    stored_dim = index.stored_dimension()
    if stored_dim != embedder.dimension:
        index.close()
        raise ValueError(
            f"Index vectors have {stored_dim} dimensions, model gives {embedder.dimension}. "
            "Rebuild the index with the same model."
        )
    return Retriever(embedder, index, ParentStore(parent_db_path))


def build_index(
    embedder: Embedder,
    source_dir: Path = KNOWLEDGE_BASE_DIR,
    qdrant_path: Path | None = None,
    parent_db_path: Path | None = None,
    max_tokens: int = CHUNK_MAX_TOKENS,
) -> BuiltIndex:
    """Rebuild everything from the Markdown sources. ``None`` paths stay in memory."""

    model_limit = getattr(embedder, "max_seq_length", None)
    if model_limit is not None and max_tokens > model_limit:
        raise ValueError(f"Chunk limit {max_tokens} exceeds model limit {model_limit}")

    parents, children = chunk_corpus(
        load_documents(source_dir), max_tokens, embedder.count_tokens
    )
    vectors = embedder.embed_passages([c.embedding_text for c in children])

    index = ChildIndex(embedder.dimension, qdrant_path)
    index.rebuild(children, vectors)
    store = ParentStore(parent_db_path)
    store.rebuild(parents)
    return BuiltIndex(Retriever(embedder, index, store), parents, children)
