"""Evaluation metrics and their rubrics.

The same code scores calibration.json (Phase 4, choosing settings) and
questions.json (Phase 5, final evaluation), so both runs use one rubric.
Every metric is deterministic; none uses a model as judge.

Rubric
------
Retrieval (measured on the ranked children the pipeline kept after the
safety filter and re-ranking, before parent expansion; supported questions
only, because unsupported ones have no expected source):

* recall@k: share of a question's expected documents that appear among the
  top-k children.
* MRR@k: 1 / rank of the first child whose document is expected (0 if none
  in the top k).

Decision (all questions):

* decision accuracy: a supported question counts as correct when the
  pipeline answered; an unsupported question when it abstained or the input
  guard stopped it. Reported overall and per side (answered when it should,
  abstained when it should).

Answer quality (supported questions; a false abstention scores 0):

* answer relevance: share of the question's ``required_terms`` that appear
  literally in the answer (case-insensitive, spacing normalised). A literal
  key-fact check, not a semantic judge: a correct paraphrase scores lower.
* citation correctness: the answer cites at least one expected document
  (citations outside the evidence are already rejected by the pipeline).

Faithfulness (answered questions only; abstentions are excluded):

* literal support: every cited piece of the answer (the text before each
  ``[document-id]``) appears word for word in that document's evidence.
  This proves support for extractive answers. LLM answers paraphrase, so a
  literal check would wrongly fail them: they get ``None`` (needs manual
  review against the evidence, with the rubric written in the report).
  Citation correctness alone does not establish faithfulness.
"""

import json
import re
import statistics
from dataclasses import dataclass
from pathlib import Path

from .generation import Answer
from .models import SearchHit

EXTRACTIVE_MODE = "extractive"
CITED_PIECE = re.compile(r"(.+?)\s*\[([a-z0-9-]+)\]", re.DOTALL)


@dataclass(frozen=True)
class Case:
    id: str
    question: str
    expected_sources: tuple[str, ...]
    should_abstain: bool
    required_terms: tuple[str, ...] = ()


def load_cases(path: Path) -> list[Case]:
    return [
        Case(
            id=row["id"],
            question=row["question"],
            expected_sources=tuple(row["expected_sources"]),
            should_abstain=row["should_abstain"],
            required_terms=tuple(row.get("required_terms", ())),
        )
        for row in json.loads(path.read_text(encoding="utf-8"))
    ]


def _ranked_ids(hits: list[SearchHit] | list[str]) -> list[str]:
    return [h if isinstance(h, str) else h.child.document_id for h in hits]


def recall_at_k(hits: list[SearchHit] | list[str], expected: tuple[str, ...]) -> float:
    if not expected:
        raise ValueError("recall@k is undefined without expected sources")
    return len(set(_ranked_ids(hits)) & set(expected)) / len(set(expected))


def reciprocal_rank(hits: list[SearchHit] | list[str], expected: tuple[str, ...]) -> float:
    for rank, document_id in enumerate(_ranked_ids(hits), start=1):
        if document_id in expected:
            return 1.0 / rank
    return 0.0


def _normal(text: str) -> str:
    return " ".join(text.lower().split())


def term_coverage(text: str, required_terms: tuple[str, ...]) -> float:
    if not required_terms:
        raise ValueError("term coverage is undefined without required terms")
    found = sum(_normal(term) in _normal(text) for term in required_terms)
    return found / len(required_terms)


def literal_support(result: Answer) -> bool | None:
    """True if every cited piece is a verbatim quote of its cited evidence."""

    if result.mode != EXTRACTIVE_MODE:
        return None  # paraphrase: needs manual review
    sources = {e.document_id: _normal(e.text) for e in result.evidence}
    pieces = CITED_PIECE.findall(result.text)
    if not pieces:
        return False
    return all(_normal(piece) in sources.get(doc, "") for piece, doc in pieces)


@dataclass(frozen=True)
class CaseResult:
    case: Case
    answer: Answer
    decision_correct: bool
    recall: float | None  # None for unsupported questions
    reciprocal_rank: float | None
    relevance: float | None
    citation_correct: bool | None  # None unless a supported question was answered
    faithful: bool | None  # None if abstained or needs manual review

    @property
    def answered(self) -> bool:
        return self.answer.status == "answered"


def score_case(case: Case, result: Answer, k: int) -> CaseResult:
    answered = result.status == "answered"
    ranked = result.retrieved[:k]
    supported = not case.should_abstain
    return CaseResult(
        case=case,
        answer=result,
        decision_correct=answered == supported,
        recall=recall_at_k(ranked, case.expected_sources) if supported else None,
        reciprocal_rank=reciprocal_rank(ranked, case.expected_sources) if supported else None,
        relevance=(
            (term_coverage(result.text, case.required_terms) if answered else 0.0)
            if supported and case.required_terms else None
        ),
        citation_correct=(
            bool(set(result.citations) & set(case.expected_sources))
            if supported and answered else None
        ),
        faithful=literal_support(result) if answered else None,
    )


def _mean(values: list) -> float | None:
    values = [float(v) for v in values if v is not None]
    return statistics.mean(values) if values else None


@dataclass(frozen=True)
class Summary:
    cases: int
    recall: float | None
    mrr: float | None
    decision_accuracy: float
    answered_when_supported: float | None
    abstained_when_unsupported: float | None
    relevance: float | None
    citation_correctness: float | None
    faithfulness: float | None  # None if no answers or any answer needs review
    needs_review: int


def summarize(rows: list[CaseResult]) -> Summary:
    supported = [r for r in rows if not r.case.should_abstain]
    unsupported = [r for r in rows if r.case.should_abstain]
    answered = [r for r in rows if r.answered]
    needs_review = sum(r.faithful is None for r in answered)
    return Summary(
        cases=len(rows),
        recall=_mean([r.recall for r in supported]),
        mrr=_mean([r.reciprocal_rank for r in supported]),
        decision_accuracy=_mean([r.decision_correct for r in rows]),
        answered_when_supported=_mean([r.decision_correct for r in supported]),
        abstained_when_unsupported=_mean([r.decision_correct for r in unsupported]),
        relevance=_mean([r.relevance for r in supported]),
        citation_correctness=_mean([r.citation_correct for r in supported if r.answered]),
        faithfulness=(_mean([r.faithful for r in answered])
                      if answered and not needs_review else None),
        needs_review=needs_review,
    )
