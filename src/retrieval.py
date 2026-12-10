"""Qdrant child index and the parent-document retriever.

Each child has two vectors in Qdrant:
  "dense" - MPNet embedding (meaning), cosine distance
  "bm25"  - sparse keyword weights (exact words, codes, numbers), IDF by Qdrant

Search flow:  question -> dense and/or BM25 search -> RRF fusion (hybrid)
              -> top-k children -> deduplicate by parent_id
              -> full sections (SQLite)
"""

from pathlib import Path
from uuid import NAMESPACE_URL, uuid5

import numpy as np
from qdrant_client import QdrantClient, models

from .config import HYBRID_CANDIDATES, HYBRID_WEIGHTS, SEARCH_MODE, SEARCH_MODES
from .embeddings import Embedder
from .lexical import document_vectors, query_vector
from .models import Child, RetrievedParent, SearchHit
from .parent_store import ParentStore

COLLECTION = "northstar_children"
DENSE = "dense"
SPARSE = "bm25"


class ChildIndex:
    """Dense + BM25 vectors of all children plus their metadata (payload) in local Qdrant."""

    def __init__(self, dimension: int, path: Path | None = None) -> None:
        """``path=None`` keeps the collection in memory."""

        self.dimension = dimension
        self.client = QdrantClient(":memory:") if path is None else QdrantClient(path=str(path))

    def rebuild(self, children: list[Child], vectors: np.ndarray) -> None:
        """Recreate the collection so stale chunks cannot survive a source change."""

        if vectors.shape != (len(children), self.dimension):
            raise ValueError("Need exactly one vector of the right size per child")
        if self.client.collection_exists(COLLECTION):
            self.client.delete_collection(COLLECTION)
        self.client.create_collection(
            COLLECTION,
            vectors_config={
                DENSE: models.VectorParams(size=self.dimension, distance=models.Distance.COSINE)
            },
            sparse_vectors_config={SPARSE: models.SparseVectorParams(modifier=models.Modifier.IDF)},
        )
        sparse = document_vectors([c.embedding_text for c in children])
        self.client.upsert(
            COLLECTION,
            points=[
                models.PointStruct(
                    id=str(uuid5(NAMESPACE_URL, child.chunk_id)),
                    vector={DENSE: vector.tolist(), SPARSE: keywords},
                    payload=child.payload(),
                )
                for child, vector, keywords in zip(children, vectors, sparse, strict=True)
            ],
        )

    def search(self, query_vector: np.ndarray, limit: int) -> list[SearchHit]:
        """Dense (semantic) search only."""

        response = self.client.query_points(
            COLLECTION, query=query_vector.tolist(), using=DENSE, limit=limit, with_payload=True
        )
        return [
            SearchHit(child=Child(**p.payload), score=float(p.score), cosine=float(p.score))
            for p in response.points
        ]

    def search_lexical(
        self, question: str, limit: int, dense_query: np.ndarray | None = None
    ) -> list[SearchHit]:
        """BM25 keyword search only. Empty when the question has no content words."""

        sparse = query_vector(question)
        if sparse is None:
            return []
        response = self.client.query_points(
            COLLECTION, query=sparse, using=SPARSE, limit=limit,
            with_payload=True, with_vectors=[DENSE],
        )
        return self._hits(response.points, dense_query)

    def search_hybrid(
        self, dense_query: np.ndarray, question: str, limit: int,
        candidates: int = HYBRID_CANDIDATES,
    ) -> list[SearchHit]:
        """Dense and BM25 candidates fused with weighted Reciprocal Rank Fusion (RRF).

        RRF uses ranks, not raw scores, so cosine and BM25 scales never mix.
        Each list's contribution is multiplied by its weight (HYBRID_WEIGHTS).
        """

        prefetch = [models.Prefetch(query=dense_query.tolist(), using=DENSE, limit=candidates)]
        weights = [HYBRID_WEIGHTS[0]]
        sparse = query_vector(question)
        if sparse is not None:
            prefetch.append(models.Prefetch(query=sparse, using=SPARSE, limit=candidates))
            weights.append(HYBRID_WEIGHTS[1])
        response = self.client.query_points(
            COLLECTION, prefetch=prefetch, query=models.RrfQuery(rrf=models.Rrf(weights=weights)),
            limit=limit, with_payload=True, with_vectors=[DENSE],
        )
        return self._hits(response.points, dense_query)

    @staticmethod
    def _hits(points, dense_query: np.ndarray | None) -> list[SearchHit]:
        """Attach the cosine similarity, so thresholds work in every mode."""

        hits = []
        for p in points:
            cosine = None
            if dense_query is not None:
                stored = np.asarray(p.vector[DENSE])  # Qdrant stores cosine vectors normalised
                cosine = float(stored @ dense_query / (np.linalg.norm(dense_query) or 1.0))
            hits.append(SearchHit(child=Child(**p.payload), score=float(p.score), cosine=cosine))
        return hits

    def count(self) -> int:
        return self.client.count(COLLECTION).count

    def stored_dimension(self) -> int:
        """Vector size of the existing collection (to catch a model mismatch)."""

        return self.client.get_collection(COLLECTION).config.params.vectors[DENSE].size

    def close(self) -> None:
        self.client.close()


def group_by_parent(hits: list[SearchHit]) -> list[tuple[str, float, tuple[str, ...]]]:
    """Deduplicate hits by parent, keeping rank order of each parent's best child.

    The parent's score is the highest cosine similarity of its children (the
    raw score only when no cosine is known), so it stays comparable across
    search modes and usable for the evidence threshold.
    """

    groups: dict[str, list[SearchHit]] = {}
    for hit in hits:  # hits arrive best-first
        groups.setdefault(hit.child.parent_id, []).append(hit)
    return [
        (
            parent_id,
            max(h.cosine if h.cosine is not None else h.score for h in group),
            tuple(h.child.chunk_id for h in group),
        )
        for parent_id, group in groups.items()
    ]


class Retriever:
    """Search small children, return whole parent sections."""

    def __init__(self, embedder: Embedder, index: ChildIndex, parents: ParentStore) -> None:
        self.embedder = embedder
        self.index = index
        self.parents = parents

    def search_children(
        self, question: str, top_k: int, mode: str = SEARCH_MODE
    ) -> list[SearchHit]:
        if mode not in SEARCH_MODES:
            raise ValueError(f"Unknown search mode {mode!r}; use one of {SEARCH_MODES}")
        dense_query = self.embedder.embed_query(question)
        if mode == "dense":
            return self.index.search(dense_query, top_k)
        if mode == "lexical":
            return self.index.search_lexical(question, top_k, dense_query)
        return self.index.search_hybrid(dense_query, question, top_k)

    def retrieve(
        self, question: str, top_k: int, mode: str = SEARCH_MODE
    ) -> tuple[list[SearchHit], list[RetrievedParent]]:
        """Return the raw child hits (for metrics) and the expanded parents (for generation)."""

        hits = self.search_children(question, top_k, mode)
        grouped = group_by_parent(hits)
        sections = self.parents.get_many([parent_id for parent_id, _, _ in grouped])
        return hits, [
            RetrievedParent(parent=section, best_score=score, matched_chunk_ids=chunk_ids)
            for section, (_, score, chunk_ids) in zip(sections, grouped, strict=True)
        ]
