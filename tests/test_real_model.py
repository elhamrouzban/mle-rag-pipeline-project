"""Checks with the real default model. Skipped if it is not in the local cache."""

import pytest

from src.config import CHUNK_MAX_TOKENS, DEFAULT_MODEL_KEY, EMBEDDING_MODELS

try:
    from src.embeddings import SentenceTransformerEmbedder

    EMBEDDER = SentenceTransformerEmbedder(
        EMBEDDING_MODELS[DEFAULT_MODEL_KEY], local_files_only=True
    )
except OSError:  # model not cached and downloads are off
    EMBEDDER = None

pytestmark = pytest.mark.skipif(EMBEDDER is None, reason="embedding model not cached")


def test_chunk_limit_fits_the_model():
    assert CHUNK_MAX_TOKENS <= EMBEDDER.max_seq_length


def test_vectors_are_unit_length_with_model_dimension():
    vectors = EMBEDDER.embed_passages(["Refunds And Duplicate Payments\nSome text."])
    assert vectors.shape == (1, EMBEDDER.dimension)
    assert abs(float((vectors[0] ** 2).sum()) - 1.0) < 1e-4


def test_semantic_match_without_shared_words():
    """'charged twice' must find 'duplicate payments' (no keyword overlap needed)."""

    query = EMBEDDER.embed_query("I was charged twice")
    related, unrelated = EMBEDDER.embed_passages(
        ["Northstar refunds duplicate payments.", "Password reset links expire after 20 minutes."]
    )
    assert float(query @ related) > float(query @ unrelated)
