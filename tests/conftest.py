import hashlib
import re

import numpy as np
import pytest


class FakeEmbedder:
    """Bag-of-words hashing embedder: deterministic, fast, no model download.

    Only for tests of plumbing (chunking, storage, ranking order). Real
    retrieval quality is measured with the real models, not with this.
    """

    name = "fake-hash"
    max_seq_length = 512

    def __init__(self, dimension: int = 256) -> None:
        self._dimension = dimension

    @property
    def dimension(self) -> int:
        return self._dimension

    def count_tokens(self, text: str) -> int:
        return len(text.split())

    def _vector(self, text: str) -> np.ndarray:
        vector = np.zeros(self._dimension, dtype=np.float32)
        for token in re.findall(r"[a-z0-9]+", text.lower()):
            digest = hashlib.sha256(token.encode()).digest()
            vector[int.from_bytes(digest[:4], "big") % self._dimension] += 1.0
        norm = np.linalg.norm(vector)
        return vector / norm if norm else vector

    def embed_passages(self, texts: list[str]) -> np.ndarray:
        return np.stack([self._vector(t) for t in texts])

    def embed_query(self, text: str) -> np.ndarray:
        return self._vector(text)


@pytest.fixture
def fake_embedder() -> FakeEmbedder:
    return FakeEmbedder()


class FakeReranker:
    """Share of the question's words found in the text: deterministic, no model.

    Only for plumbing tests (order, top-k, which hits reach the re-ranker).
    """

    def __init__(self) -> None:
        self.seen: list[str] = []  # texts that were scored

    def score(self, question: str, texts: list[str]) -> list[float]:
        self.seen.extend(texts)
        words = set(re.findall(r"[a-z0-9]+", question.lower()))
        return [
            len(words & set(re.findall(r"[a-z0-9]+", t.lower()))) / (len(words) or 1)
            for t in texts
        ]


@pytest.fixture
def fake_reranker() -> FakeReranker:
    return FakeReranker()
