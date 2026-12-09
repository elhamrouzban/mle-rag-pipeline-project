import pytest

from src.config import EVALUATION_DIR
from src.evaluation import load_cases, recall_at_k, reciprocal_rank
from src.models import Child, SearchHit


def hits_for(*document_ids: str) -> list[SearchHit]:
    return [
        SearchHit(Child(f"{d}-{i}", d, "T", "T", f"{d}-s0", 0, 0, 1, i, "x", "x.md"), 1.0)
        for i, d in enumerate(document_ids)
    ]


def test_recall_counts_expected_documents_found():
    assert recall_at_k(hits_for("a", "b", "c"), ("a", "z")) == 0.5
    assert recall_at_k(hits_for("a", "a", "b"), ("a",)) == 1.0


def test_recall_undefined_without_expected_sources():
    with pytest.raises(ValueError):
        recall_at_k(hits_for("a"), ())


def test_reciprocal_rank_uses_first_relevant_child():
    assert reciprocal_rank(hits_for("x", "a", "a"), ("a",)) == 0.5
    assert reciprocal_rank(hits_for("x", "y"), ("a",)) == 0.0


def test_calibration_cases_load():
    cases = load_cases(EVALUATION_DIR / "calibration.json")
    assert len(cases) == 6
    assert sum(c.should_abstain for c in cases) == 3
