import numpy as np
import pytest

from src.indexing import build_index
from src.models import Child, SearchHit
from src.retrieval import ChildIndex, group_by_parent


@pytest.fixture
def built(fake_embedder):
    index = build_index(fake_embedder)
    yield index
    index.close()


def test_index_holds_every_child_and_parent(built):
    assert built.retriever.index.count() == 22
    assert built.retriever.parents.count() == 10


def test_payload_round_trips_all_metadata(built):
    hits = built.retriever.search_children("duplicate payments invoice refund", 1)
    original = next(c for c in built.children if c.chunk_id == hits[0].child.chunk_id)
    assert hits[0].child == original


def test_search_finds_the_matching_policy(built):
    hits = built.retriever.search_children("password reset link expires", 3)
    assert hits[0].child.document_id == "account-password"
    assert [h.score for h in hits] == sorted((h.score for h in hits), reverse=True)


def test_retrieve_expands_children_to_unique_parents(built):
    hits, parents = built.retriever.retrieve("duplicate payment refund invoice finance", 5)
    parent_ids = [p.parent.parent_id for p in parents]
    assert len(parent_ids) == len(set(parent_ids))
    assert {h.child.parent_id for h in hits} == set(parent_ids)
    for retrieved in parents:  # the section contains every matched clean child
        for chunk_id in retrieved.matched_chunk_ids:
            child = next(c for c in built.children if c.chunk_id == chunk_id)
            assert (child.text in retrieved.parent.text) != child.injection_detected


def _hit(chunk_id: str, parent_id: str, score: float) -> SearchHit:
    child = Child(chunk_id, "doc", "T", "T", parent_id, 0, 0, 1, 0, "x", "doc.md")
    return SearchHit(child=child, score=score)


def test_group_by_parent_deduplicates_and_keeps_rank_order():
    hits = [_hit("a-p0", "A", 0.9), _hit("b-p0", "B", 0.8), _hit("a-p1", "A", 0.7)]
    assert group_by_parent(hits) == [("A", 0.9, ("a-p0", "a-p1")), ("B", 0.8, ("b-p0",))]


def test_rebuild_rejects_wrong_vector_shape(fake_embedder):
    index = ChildIndex(fake_embedder.dimension)
    child = _hit("a", "A", 0).child
    with pytest.raises(ValueError, match="one vector"):
        index.rebuild([child], np.zeros((2, fake_embedder.dimension), dtype=np.float32))


def test_chunk_limit_above_model_limit_is_rejected(fake_embedder):
    with pytest.raises(ValueError, match="exceeds model limit"):
        build_index(fake_embedder, max_tokens=fake_embedder.max_seq_length + 1)
