"""Retrieval metrics. Generation metrics are added in Phase 5.

Rubric
------
* recall@k: share of a question's expected documents that appear among the
  top-k retrieved children. Averaged over answerable questions.
* MRR@k: 1 / rank of the first child whose document is expected (0 if none
  in the top k). Averaged over answerable questions.
* Both are measured on children, before parent expansion, so they reflect
  search quality only. Questions that must abstain have no expected source
  and are excluded; their top score is reported for threshold work instead.
"""

import json
from dataclasses import dataclass
from pathlib import Path

from .models import SearchHit


@dataclass(frozen=True)
class Case:
    id: str
    question: str
    expected_sources: tuple[str, ...]
    should_abstain: bool


def load_cases(path: Path) -> list[Case]:
    return [
        Case(
            id=row["id"],
            question=row["question"],
            expected_sources=tuple(row["expected_sources"]),
            should_abstain=row["should_abstain"],
        )
        for row in json.loads(path.read_text(encoding="utf-8"))
    ]


def recall_at_k(hits: list[SearchHit], expected: tuple[str, ...]) -> float:
    if not expected:
        raise ValueError("recall@k is undefined without expected sources")
    retrieved = {hit.child.document_id for hit in hits}
    return len(retrieved & set(expected)) / len(set(expected))


def reciprocal_rank(hits: list[SearchHit], expected: tuple[str, ...]) -> float:
    for rank, hit in enumerate(hits, start=1):
        if hit.child.document_id in expected:
            return 1.0 / rank
    return 0.0
