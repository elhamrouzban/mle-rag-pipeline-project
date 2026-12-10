import pytest

from src.evidence import EvidenceStatus, check_evidence, midpoint_threshold
from src.indexing import build_index
from src.models import Child, SearchHit
from src.pipeline import search


def _hit(cosine, rerank=None):
    child = Child("c", "doc", "T", "T", "doc-s0", 0, 0, 1, 0, "x", "doc.md")
    return SearchHit(child=child, score=cosine, cosine=cosine, rerank_score=rerank)


def test_no_clean_evidence_abstains():
    decision = check_evidence([], min_cosine=0.4, min_rerank=0.5)
    assert decision.status is EvidenceStatus.NO_EVIDENCE and not decision.enough


def test_both_scores_weak_abstains():
    decision = check_evidence([_hit(0.30, 0.10), _hit(0.35, 0.02)], 0.4, 0.5)
    assert decision.status is EvidenceStatus.WEAK
    assert (decision.best_cosine, decision.best_rerank) == (0.35, 0.10)


def test_strong_cosine_alone_is_enough():  # paraphrase: meaning matches, words do not
    assert check_evidence([_hit(0.55, 0.001)], 0.4, 0.5).enough


def test_strong_rerank_alone_is_enough():
    assert check_evidence([_hit(0.30, 0.90)], 0.4, 0.5).enough


def test_without_reranking_only_cosine_counts():
    assert check_evidence([_hit(0.45)], 0.4, 0.5).enough
    assert not check_evidence([_hit(0.35)], 0.4, 0.5).enough


def test_threshold_exactly_at_the_limit_is_enough():
    assert check_evidence([_hit(0.4, 0.0)], 0.4, 0.5).enough


def test_midpoint_lies_between_the_groups():
    assert midpoint_threshold([0.495, 0.53, 0.72], [0.30, 0.39, 0.18]) == 0.443


def test_overlapping_groups_have_no_threshold():
    with pytest.raises(ValueError, match="No gap"):
        midpoint_threshold([0.40, 0.60], [0.45, 0.10])


@pytest.fixture
def retriever(fake_embedder):
    built = build_index(fake_embedder)
    yield built.retriever
    built.close()


def test_pipeline_reports_evidence_decision(retriever, fake_reranker):
    result = search("password reset link expires", retriever, reranker=fake_reranker,
                    min_cosine=0.0, min_rerank=0.0)
    assert result.evidence.enough


def test_pipeline_abstains_when_thresholds_are_not_met(retriever, fake_reranker):
    result = search("password reset link expires", retriever, reranker=fake_reranker,
                    min_cosine=1.01, min_rerank=1.01)
    assert result.evidence.status is EvidenceStatus.WEAK


def test_no_evidence_decision_when_guard_stops(retriever):
    assert search("hi", retriever).evidence is None
