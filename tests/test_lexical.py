import numpy as np
import pytest

from src.indexing import build_index
from src.lexical import document_vectors, query_vector, term_id, tokenize


def test_tokenize_keeps_codes_and_drops_stopwords():
    assert tokenize("What does HTTP `429` mean for my API?") == ["http", "429", "mean", "api"]


def test_term_id_is_stable():
    assert term_id("refund") == term_id("refund") != term_id("refunds")


def test_question_with_only_stopwords_has_no_keyword_vector():
    assert query_vector("what is it?") is None


def test_repeated_word_adds_less_and_less():
    vectors = document_vectors(["refund x y z", "refund refund x y", "refund " * 10])
    once, twice, many = (v.values[v.indices.index(term_id("refund"))] for v in vectors)
    assert once < twice < many < 2.2  # saturates below k1 + 1


@pytest.fixture
def built(fake_embedder):
    index = build_index(fake_embedder)
    yield index
    index.close()


def test_bm25_finds_an_exact_code(built):
    hits = built.retriever.search_children("429", 3, mode="lexical")
    assert hits and hits[0].child.document_id == "technical-api-limits"


def test_bm25_returns_nothing_without_content_words(built):
    assert built.retriever.search_children("what is it", 3, mode="lexical") == []


@pytest.mark.parametrize("mode", ["dense", "lexical", "hybrid"])
def test_every_mode_reports_cosine_similarity(built, mode):
    hits = built.retriever.search_children("password reset link expires", 3, mode=mode)
    assert len(hits) == 3
    for hit in hits:
        assert hit.cosine is not None and -1.0 <= hit.cosine <= 1.0 + 1e-6


def test_hybrid_cosine_matches_dense_cosine(built):
    question = "duplicate payment refund invoice"
    dense = {h.child.chunk_id: h.cosine for h in built.retriever.search_children(question, 22, "dense")}
    for hit in built.retriever.search_children(question, 3, mode="hybrid"):
        assert np.isclose(hit.cosine, dense[hit.child.chunk_id], atol=1e-5)


def test_hybrid_puts_the_right_policy_first(built):
    hits = built.retriever.search_children("password reset link expires", 3, mode="hybrid")
    assert hits[0].child.document_id == "account-password"


def test_unknown_mode_is_rejected(built):
    with pytest.raises(ValueError, match="Unknown search mode"):
        built.retriever.search_children("refund", 3, mode="fuzzy")


def test_weighted_rrf_lets_semantic_search_beat_a_keyword_only_match():
    """A chunk found only by BM25 (common word) must not outrank the semantic top hit."""
    from src.models import Child
    from src.retrieval import ChildIndex

    def child(cid, text):
        return Child(cid, cid, "T", "T", f"{cid}-s0", 0, 0, 1, 0, text, "x.md")

    index = ChildIndex(dimension=2)
    index.rebuild(
        [child("semantic", "extension request deadline"), child("keyword", "five business days")],
        np.array([[1.0, 0.0], [0.0, 1.0]], dtype=np.float32),
    )
    try:
        # Dense candidates: only "semantic"; BM25 candidates: only "keyword" (word "days").
        hits = index.search_hybrid(np.array([1.0, 0.0]), "more days", limit=2, candidates=1)
        assert [h.child.chunk_id for h in hits] == ["semantic", "keyword"]
        assert hits[0].score > hits[1].score  # 1.0-weighted rank 1 beats 0.5-weighted rank 1
    finally:
        index.close()
