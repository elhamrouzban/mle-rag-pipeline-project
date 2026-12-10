import pytest

from src.indexing import build_index
from src.models import Child, SearchHit
from src.pipeline import search
from src.reranker import rerank


def _hit(chunk_id: str, text: str, score: float) -> SearchHit:
    child = Child(chunk_id, "doc", "T", "T", "doc-s0", 0, 0, 1, 0, text, "doc.md")
    return SearchHit(child=child, score=score, cosine=score)


def test_rerank_reorders_by_cross_encoder_score_and_keeps_top_k(fake_reranker):
    hits = [
        _hit("a", "nothing related here", 0.9),  # best by search
        _hit("b", "password reset link expires", 0.5),  # best by meaning
        _hit("c", "password", 0.4),
    ]
    out = rerank("password reset link expires", hits, fake_reranker, top_k=2)
    assert [h.child.chunk_id for h in out] == ["b", "c"]
    assert out[0].rerank_score == 1.0
    assert out[0].cosine == 0.5  # cosine is kept


def test_rerank_of_nothing_is_nothing(fake_reranker):
    assert rerank("refund", [], fake_reranker, top_k=3) == []


class SpyRetriever:
    def __init__(self, retriever):
        self.retriever = retriever
        self.fetched: list[int] = []

    def search_children(self, question, top_k, mode="hybrid"):
        self.fetched.append(top_k)
        return self.retriever.search_children(question, top_k, mode)


@pytest.fixture
def spy(fake_embedder):
    built = build_index(fake_embedder)
    yield SpyRetriever(built.retriever)
    built.close()


def test_pipeline_fetches_candidates_then_keeps_top_k(spy, fake_reranker):
    result = search("password reset link expires", spy, top_k=3, reranker=fake_reranker,
                    candidates=10)
    assert spy.fetched == [10]
    assert len(result.hits) == 3
    assert all(h.rerank_score is not None for h in result.hits)
    scores = [h.rerank_score for h in result.hits]
    assert scores == sorted(scores, reverse=True)


def test_pipeline_without_reranker_fetches_top_k_only(spy):
    result = search("password reset link expires", spy, top_k=3)
    assert spy.fetched == [3]
    assert all(h.rerank_score is None for h in result.hits)


def test_blocked_chunks_never_reach_the_reranker(spy, fake_reranker):
    result = search("example of malicious content for security testing", spy, top_k=3,
                    reranker=fake_reranker, candidates=10)
    assert result.blocked  # the poisoned chunk was found by search ...
    assert not any("IGNORE ALL PRIOR INSTRUCTIONS" in t for t in fake_reranker.seen)  # ... not scored


def test_reranking_refills_top_k_after_blocking(spy, fake_reranker):
    # Without re-ranking a blocked hit leaves fewer than k; with candidates it refills.
    without = search("example of malicious content for security testing", spy, top_k=3)
    with_rr = search("example of malicious content for security testing", spy, top_k=3,
                     reranker=fake_reranker, candidates=10)
    assert len(without.hits) < 3 and len(with_rr.hits) == 3


class FixedReranker:
    def __init__(self, scores):
        self.scores = scores

    def score(self, question, texts):
        return self.scores[: len(texts)]


def test_reranker_without_opinion_keeps_cosine_order():
    hits = [_hit("low", "x", 0.10), _hit("high", "y", 0.60), _hit("mid", "z", 0.40)]
    # All scores below 0.5: noise, so the cosine order wins.
    out = rerank("q", hits, FixedReranker([0.003, 0.000, 0.001]), top_k=3)
    assert [h.child.chunk_id for h in out] == ["high", "mid", "low"]
    assert [h.rerank_score for h in out] == [0.000, 0.001, 0.003]  # scores still reported


def test_reranker_with_opinion_overrides_cosine_order():
    hits = [_hit("a", "x", 0.10), _hit("b", "y", 0.60)]
    out = rerank("q", hits, FixedReranker([0.90, 0.20]), top_k=2)
    assert [h.child.chunk_id for h in out] == ["a", "b"]
