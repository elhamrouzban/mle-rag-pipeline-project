import pytest

from src.config import EVALUATION_DIR
from src.evaluation import (
    Case,
    literal_support,
    load_cases,
    recall_at_k,
    reciprocal_rank,
    score_case,
    summarize,
    term_coverage,
)
from src.generation import Answer, Evidence, citations_in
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


# --- End-to-end scoring (Phase 4/5 rubric) ---

EVIDENCE = [Evidence("billing-refunds", "p1", "Refunds",
                     "Include the invoice number.\n\nAdd the payment references too.")]
SUPPORTED = Case("q1", "?", ("billing-refunds",), False, ("invoice number", "payment references"))
UNSUPPORTED = Case("q2", "?", (), True)


def answered(text, mode="extractive", retrieved=("billing-refunds",)):
    return Answer("answered", text, citations_in(text), mode=mode,
                  evidence=EVIDENCE, retrieved=list(retrieved))


def abstained(retrieved=()):
    return Answer("abstained", "No.", reason="weak", retrieved=list(retrieved))


def test_term_coverage_is_case_and_spacing_insensitive():
    assert term_coverage("Send the Invoice\n number", ("invoice number", "payment references")) == 0.5


def test_literal_support_accepts_verbatim_quotes_only():
    assert literal_support(answered("Include the invoice number. [billing-refunds]"))
    assert not literal_support(answered("Include the receipt. [billing-refunds]"))
    assert not literal_support(answered("Include the invoice number. [other-doc]"))
    assert not literal_support(answered("No citation at all."))


def test_literal_support_leaves_llm_paraphrase_for_manual_review():
    assert literal_support(answered("Send your invoice number [billing-refunds]", mode="llm x")) is None


def test_supported_case_answered_well_scores_full_marks():
    text = "Include the invoice number. [billing-refunds] Add the payment references too. [billing-refunds]"
    row = score_case(SUPPORTED, answered(text, retrieved=("x", "billing-refunds")), k=3)
    assert row.decision_correct and row.citation_correct and row.faithful
    assert (row.recall, row.reciprocal_rank, row.relevance) == (1.0, 0.5, 1.0)


def test_false_abstention_scores_zero_relevance_but_keeps_retrieval_metrics():
    row = score_case(SUPPORTED, abstained(retrieved=("billing-refunds",)), k=3)
    assert not row.decision_correct
    assert (row.recall, row.relevance, row.citation_correct, row.faithful) == (1.0, 0.0, None, None)


def test_retrieval_metrics_use_only_top_k():
    row = score_case(SUPPORTED, abstained(retrieved=("a", "b", "billing-refunds")), k=2)
    assert (row.recall, row.reciprocal_rank) == (0.0, 0.0)


def test_unsupported_case_is_right_when_abstained_and_has_no_retrieval_metrics():
    row = score_case(UNSUPPORTED, abstained(), k=3)
    assert row.decision_correct and row.recall is None and row.relevance is None
    assert not score_case(UNSUPPORTED, answered("Include the invoice number. [billing-refunds]"),
                          k=3).decision_correct


def test_summary_withholds_faithfulness_when_an_answer_needs_review():
    good = score_case(SUPPORTED, answered("Include the invoice number. [billing-refunds]"), k=3)
    llm = score_case(SUPPORTED, answered("Send the invoice number [billing-refunds]", mode="llm x"), k=3)
    assert summarize([good]).faithfulness == 1.0
    mixed = summarize([good, llm, score_case(UNSUPPORTED, abstained(), k=3)])
    assert mixed.faithfulness is None and mixed.needs_review == 1
    assert mixed.decision_accuracy == 1.0 and mixed.abstained_when_unsupported == 1.0
