"""The question pipeline: runs each step in order.

Every step keeps one job (input guard checks, retriever searches); this
module only decides the order and when to stop.

    question -> 1. input guard -> 2. search children -> ...
"""

from dataclasses import dataclass, field

from .config import SEARCH_MODE, TOP_K
from .input_guard import GuardResult, check_question
from .models import SearchHit
from .retrieval import Retriever


@dataclass(frozen=True)
class SearchResult:
    guard: GuardResult  # what the input guard decided
    hits: list[SearchHit] = field(default_factory=list)  # empty when the guard stopped

    @property
    def searched(self) -> bool:
        return self.guard.should_continue


def search(
    raw_question: str | None, retriever: Retriever, top_k: int = TOP_K, mode: str = SEARCH_MODE
) -> SearchResult:
    """Step 1 (input guard), then step 2 (search) with the cleaned question only."""

    guard = check_question(raw_question)
    if not guard.should_continue:  # empty, small talk, too long: canned reply, no search
        return SearchResult(guard=guard)
    return SearchResult(guard=guard, hits=retriever.search_children(guard.question, top_k, mode))
