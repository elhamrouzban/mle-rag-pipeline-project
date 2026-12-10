"""Qdrant child index and the parent-document retriever.

Search flow:  question -> vector -> top-k children (Qdrant)
              -> deduplicate by parent_id -> full sections (SQLite)
"""

from pathlib import Path
from uuid import NAMESPACE_URL, uuid5

import numpy as np
from qdrant_client import QdrantClient, models

from .embeddings import Embedder
from .models import Child, RetrievedParent, SearchHit
from .parent_store import ParentStore

COLLECTION = "northstar_children"


class ChildIndex:
    """Vectors of all children plus their metadata (payload) in local Qdrant."""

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
            vectors_config=models.VectorParams(
                size=self.dimension, distance=models.Distance.COSINE
            ),
        )
        self.client.upsert(
            COLLECTION,
            points=[
                models.PointStruct(
                    id=str(uuid5(NAMESPACE_URL, child.chunk_id)),
                    vector=vector.tolist(),
                    payload=child.payload(),
                )
                for child, vector in zip(children, vectors, strict=True)
            ],
        )

    def search(self, query_vector: np.ndarray, limit: int) -> list[SearchHit]:
        response = self.client.query_points(
            COLLECTION, query=query_vector.tolist(), limit=limit, with_payload=True
        )
        return [
            SearchHit(child=Child(**point.payload), score=float(point.score))
            for point in response.points
        ]

    def count(self) -> int:
        return self.client.count(COLLECTION).count

    def stored_dimension(self) -> int:
        """Vector size of the existing collection (to catch a model mismatch)."""

        return self.client.get_collection(COLLECTION).config.params.vectors.size

    def close(self) -> None:
        self.client.close()


def group_by_parent(hits: list[SearchHit]) -> list[tuple[str, float, tuple[str, ...]]]:
    """Deduplicate hits by parent, keeping rank order of each parent's best child."""

    groups: dict[str, list[SearchHit]] = {}
    for hit in hits:  # hits arrive best-first
        groups.setdefault(hit.child.parent_id, []).append(hit)
    return [
        (parent_id, group[0].score, tuple(h.child.chunk_id for h in group))
        for parent_id, group in groups.items()
    ]


class Retriever:
    """Search small children, return whole parent sections."""

    def __init__(self, embedder: Embedder, index: ChildIndex, parents: ParentStore) -> None:
        self.embedder = embedder
        self.index = index
        self.parents = parents

    def search_children(self, question: str, top_k: int) -> list[SearchHit]:
        return self.index.search(self.embedder.embed_query(question), top_k)

    def retrieve(self, question: str, top_k: int) -> tuple[list[SearchHit], list[RetrievedParent]]:
        """Return the raw child hits (for metrics) and the expanded parents (for generation)."""

        hits = self.search_children(question, top_k)
        grouped = group_by_parent(hits)
        sections = self.parents.get_many([parent_id for parent_id, _, _ in grouped])
        return hits, [
            RetrievedParent(parent=section, best_score=score, matched_chunk_ids=chunk_ids)
            for section, (_, score, chunk_ids) in zip(sections, grouped, strict=True)
        ]
