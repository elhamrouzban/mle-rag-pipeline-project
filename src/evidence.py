"""Pipeline step 5: is there enough evidence to answer, or must we abstain?

Rule (abstain only when *both* signals are weak):

    no clean evidence left                          -> abstain
    best cosine >= MIN_COSINE  or  best re-rank >= MIN_RERANK -> enough evidence
    otherwise                                        -> abstain

Why two signals: the bi-encoder cosine understands paraphrases but
separates answerable from unanswerable questions poorly; the cross-encoder
re-rank score separates them well but misses paraphrases ("charged twice"
vs. "duplicate payment"). Either one being strong is accepted as evidence.

Passing this step does not mean the policy *applies*: a question can be
on-topic but unsupported (step 6, applicability check).

Thresholds are chosen on calibration.json only (``midpoint_threshold``)
and frozen in src/config.py before the final evaluation set is run.
"""

from dataclasses import dataclass
from enum import Enum

from .models import SearchHit


class EvidenceStatus(str, Enum):
    ENOUGH = "enough"
    NO_EVIDENCE = "no_evidence"  # nothing left after the safety filter
    WEAK = "weak"  # both scores below their thresholds


@dataclass(frozen=True)
class EvidenceDecision:
    status: EvidenceStatus
    best_cosine: float | None
    best_rerank: float | None

    @property
    def enough(self) -> bool:
        return self.status is EvidenceStatus.ENOUGH


def best_scores(hits: list[SearchHit]) -> tuple[float | None, float | None]:
    """Highest cosine and highest re-rank score among the hits (None if absent)."""

    cosines = [h.cosine for h in hits if h.cosine is not None]
    reranks = [h.rerank_score for h in hits if h.rerank_score is not None]
    return (max(cosines) if cosines else None, max(reranks) if reranks else None)


def check_evidence(
    hits: list[SearchHit], min_cosine: float, min_rerank: float
) -> EvidenceDecision:
    best_cos, best_rr = best_scores(hits)
    if not hits:
        return EvidenceDecision(EvidenceStatus.NO_EVIDENCE, None, None)
    strong_cosine = best_cos is not None and best_cos >= min_cosine
    strong_rerank = best_rr is not None and best_rr >= min_rerank
    status = EvidenceStatus.ENOUGH if strong_cosine or strong_rerank else EvidenceStatus.WEAK
    return EvidenceDecision(status, best_cos, best_rr)


def midpoint_threshold(answerable_best: list[float], abstain_best: list[float]) -> float:
    """Calibration rule: halfway between the weakest answerable question and
    the strongest question that must abstain.

    Midpoint, not the edge, so a little noise on either side does not flip
    a decision. Raises if the two groups overlap (no threshold separates them).
    """

    low, high = min(answerable_best), max(abstain_best)
    if low <= high:
        raise ValueError(f"No gap: weakest answerable {low:.3f} <= strongest abstain {high:.3f}")
    return round((low + high) / 2, 3)
