"""The question pipeline: runs each step in order.

Every step keeps one job (input guard checks, retriever searches, safety
filter blocks, re-ranker orders); this module only decides the order and
when to stop.

    question -> 1. input guard -> 2. search children -> 3. safety filter
             -> 4. re-ranking -> ...
"""

import logging
from dataclasses import dataclass, field

from .config import RERANK_CANDIDATES, SEARCH_MODE, TOP_K
from .input_guard import GuardResult, GuardStatus, check_question
from .models import SearchHit
from .reranker import Reranker, rerank
from .retrieval import Retriever

# Safety events go to their own logger so operations can route and alert on
# them. Only IDs and statuses are logged, never question or document text.
safety_log = logging.getLogger("northstar.safety")


@dataclass(frozen=True)
class SearchResult:
    guard: GuardResult  # what the input guard decided
    hits: list[SearchHit] = field(default_factory=list)  # clean evidence; empty when stopped
    blocked: list[SearchHit] = field(default_factory=list)  # removed by the safety filter

    @property
    def searched(self) -> bool:
        return self.guard.should_continue


def filter_injected(hits: list[SearchHit]) -> tuple[list[SearchHit], list[SearchHit]]:
    """Step 3: split hits into clean evidence and chunks flagged at index time."""

    clean = [h for h in hits if not h.child.injection_detected]
    blocked = [h for h in hits if h.child.injection_detected]
    return clean, blocked


def search(
    raw_question: str | None,
    retriever: Retriever,
    top_k: int = TOP_K,
    mode: str = SEARCH_MODE,
    reranker: Reranker | None = None,
    candidates: int = RERANK_CANDIDATES,
) -> SearchResult:
    """Steps 1-4: input guard, search (cleaned question only), safety filter, re-ranking.

    With a ``reranker``, search fetches ``candidates`` children, flagged ones
    are removed, the rest are re-ranked and the best ``top_k`` are kept.
    Without one, search fetches ``top_k`` directly.
    """

    guard = check_question(raw_question)
    if guard.status is GuardStatus.INJECTION:
        safety_log.warning("safety_event=direct_injection action=refused")
    if not guard.should_continue:  # empty, small talk, too long, injection: no search
        return SearchResult(guard=guard)
    fetch = max(candidates, top_k) if reranker else top_k
    hits = retriever.search_children(guard.question, fetch, mode)
    clean, blocked = filter_injected(hits)  # before re-ranking: blocked text never reaches a model
    if blocked:
        safety_log.warning(
            "safety_event=indirect_injection action=removed_from_evidence chunks=%s",
            ",".join(h.child.chunk_id for h in blocked),
        )
    if reranker:
        clean = rerank(guard.question, clean, reranker, top_k)
    return SearchResult(guard=guard, hits=clean, blocked=blocked)
