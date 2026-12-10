"""Checks with the real default model. Skipped if it is not in the local cache."""

import pytest

from src.config import CHUNK_MAX_TOKENS, DEFAULT_MODEL_KEY, EMBEDDING_MODELS, EVALUATION_DIR, SEARCH_MODES
from src.evaluation import load_cases
from src.indexing import build_index
from src.generation import ExtractiveGenerator
from src.pipeline import answer, search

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


# --- Search with the real model (in-memory index, calibration set only) ---

CALIBRATION = load_cases(EVALUATION_DIR / "calibration.json")
ANSWERABLE = [c for c in CALIBRATION if not c.should_abstain]


@pytest.fixture(scope="module")
def retriever():
    built = build_index(EMBEDDER)
    yield built.retriever
    built.close()


@pytest.mark.parametrize("mode", SEARCH_MODES)
@pytest.mark.parametrize("case", ANSWERABLE, ids=lambda c: c.id)
def test_calibration_question_finds_its_document_first(retriever, case, mode):
    hits = retriever.search_children(case.question, 3, mode=mode)
    assert hits[0].child.document_id in case.expected_sources


def test_hybrid_finds_an_exact_error_code(retriever):
    hits = retriever.search_children("429", 3, mode="hybrid")
    assert hits[0].child.document_id == "technical-api-limits"


def test_hybrid_finds_a_paraphrase(retriever):
    hits = retriever.search_children("I got charged two times, can I get my money back?", 3)
    assert hits[0].child.document_id == "billing-refunds"


# --- Re-ranking with the real cross-encoder (skipped if not cached) ---

try:
    from src.reranker import CrossEncoderReranker

    RERANKER = CrossEncoderReranker()
except OSError:
    RERANKER = None

needs_reranker = pytest.mark.skipif(RERANKER is None, reason="re-ranker model not cached")


@needs_reranker
def test_reranker_scores_relevant_above_unrelated():
    relevant, unrelated = RERANKER.score(
        "How long does a password reset link stay valid?",
        ["Password reset links expire after 20 minutes.", "Northstar refunds duplicate payments."],
    )
    assert 0.0 <= unrelated < 0.5 < relevant <= 1.0


@needs_reranker
@pytest.mark.parametrize("case", ANSWERABLE, ids=lambda c: c.id)
def test_reranked_calibration_question_finds_its_document_first(retriever, case):
    result = search(case.question, retriever, top_k=3, reranker=RERANKER)
    assert result.hits[0].child.document_id in case.expected_sources


# --- Evidence threshold with the frozen values (calibration only) ---

@needs_reranker
@pytest.mark.parametrize("case", CALIBRATION, ids=lambda c: c.id)
def test_frozen_thresholds_decide_every_calibration_case_correctly(retriever, case):
    result = search(case.question, retriever, reranker=RERANKER)
    assert result.evidence.enough != case.should_abstain


# --- Full pipeline with the extractive generator (no API key) ---

@needs_reranker
@pytest.mark.parametrize("case", CALIBRATION, ids=lambda c: c.id)
def test_ask_answers_or_abstains_on_calibration(retriever, case):
    result = answer(case.question, retriever, ExtractiveGenerator(EMBEDDER), reranker=RERANKER)
    if case.should_abstain:
        assert result.status == "abstained"
    else:
        assert result.status == "answered"
        assert set(case.expected_sources) & set(result.citations)
        assert set(result.citations) <= set(result.evidence_ids)
