"""Pipeline step 4: re-rank the retrieved children with a cross-encoder.

Bi-encoder (our embedding model, step 2) vs. cross-encoder (this step):

* bi-encoder: question and chunk are turned into vectors *separately*, then
  compared. Fast, vectors of chunks are computed once -> good for searching
  the whole index.
* cross-encoder: question and chunk are read *together* in one pass, so the
  model sees how each word of the question relates to the chunk. More
  precise, but it must run once per (question, chunk) pair -> only for a
  short candidate list.

So: search fetches many candidates cheaply, the cross-encoder re-orders
them and we keep the best few ("retrieve and re-rank").
"""

import math
from dataclasses import replace
from typing import Protocol

from .config import RERANK_NO_OPINION, RERANKER, RerankerSpec
from .models import SearchHit


class Reranker(Protocol):
    def score(self, question: str, texts: list[str]) -> list[float]:
        """Relevance of each text to the question, 0 (unrelated) to 1 (relevant)."""
        ...


class CrossEncoderReranker:
    """``cross-encoder/ms-marco-MiniLM-L6-v2`` on CPU, from the local cache only."""

    def __init__(self, spec: RerankerSpec = RERANKER, local_files_only: bool = True) -> None:
        from sentence_transformers import CrossEncoder  # heavy import, only when used

        self.spec = spec
        self._model = CrossEncoder(
            spec.name, revision=spec.revision, device="cpu", local_files_only=local_files_only
        )

    def score(self, question: str, texts: list[str]) -> list[float]:
        if not texts:
            return []
        logits = self._model.predict([(question, text) for text in texts])
        # The model returns raw logits (about -11 to +11); the sigmoid maps
        # them to 0-1 so a threshold can be read as "probability of relevant".
        return [1.0 / (1.0 + math.exp(-float(x))) for x in logits]


def rerank(
    question: str,
    hits: list[SearchHit],
    reranker: Reranker,
    top_k: int,
    no_opinion: float = RERANK_NO_OPINION,
) -> list[SearchHit]:
    """Score every hit with the cross-encoder, best first, keep ``top_k``.

    The chunk is scored with its heading (``embedding_text``), the same text
    the embedding model saw. Cosine similarity is kept on each hit.

    Fallback: if no hit reaches ``no_opinion``, the re-ranker considers none
    of them relevant and its tiny score differences are noise; the hits are
    then ordered by cosine similarity (the semantic signal) instead.
    """

    scores = reranker.score(question, [h.child.embedding_text for h in hits])
    scored = [replace(hit, rerank_score=s) for hit, s in zip(hits, scores, strict=True)]
    if scored and max(scores) < no_opinion:
        key = lambda h: h.cosine if h.cosine is not None else h.score  # noqa: E731
    else:
        key = lambda h: h.rerank_score  # noqa: E731
    return sorted(scored, key=key, reverse=True)[:top_k]
