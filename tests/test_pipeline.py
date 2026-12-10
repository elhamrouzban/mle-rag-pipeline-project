import pytest

from src.indexing import build_index, open_index
from src.input_guard import GuardStatus
from src.pipeline import search


class SpyRetriever:
    """Records which questions reach search."""

    def __init__(self, retriever):
        self.retriever = retriever
        self.questions: list[str] = []

    def search_children(self, question, top_k, mode="hybrid"):
        self.questions.append(question)
        return self.retriever.search_children(question, top_k, mode)


@pytest.fixture
def spy(fake_embedder):
    built = build_index(fake_embedder)
    yield SpyRetriever(built.retriever)
    built.close()


@pytest.mark.parametrize("raw", ["", "   ", "hi", "Thanks!", "x" * 2000])
def test_guard_stops_before_search(spy, raw):
    result = search(raw, spy)
    assert not result.searched
    assert result.hits == []
    assert result.guard.reply
    assert spy.questions == []  # the model and the index were never touched


def test_only_the_redacted_question_reaches_search(spy):
    result = search("Reset my password, my email is anna@example.com", spy)
    assert result.guard.status is GuardStatus.OK
    assert result.guard.redactions == ["EMAIL"]
    assert spy.questions == ["Reset my password, my email is [EMAIL]"]
    assert "anna@example.com" not in spy.questions[0]


def test_normal_question_returns_ranked_hits(spy):
    result = search("password reset link expires", spy, top_k=3)
    assert result.searched
    assert len(result.hits) == 3
    assert result.hits[0].child.document_id == "account-password"


def test_open_index_reuses_a_stored_index(fake_embedder, tmp_path):
    qdrant, sqlite = tmp_path / "qdrant", tmp_path / "parents.sqlite"
    build_index(fake_embedder, qdrant_path=qdrant, parent_db_path=sqlite).close()
    retriever = open_index(fake_embedder, qdrant, sqlite)
    try:
        assert retriever.index.count() == 22
        assert retriever.parents.count() == 10
    finally:
        retriever.index.close()
        retriever.parents.close()


def test_open_index_rejects_a_different_model(fake_embedder, tmp_path):
    from tests.conftest import FakeEmbedder

    qdrant, sqlite = tmp_path / "qdrant", tmp_path / "parents.sqlite"
    build_index(fake_embedder, qdrant_path=qdrant, parent_db_path=sqlite).close()
    with pytest.raises(ValueError, match="dimensions"):
        open_index(FakeEmbedder(dimension=128), qdrant, sqlite)


def test_open_index_without_index_explains_what_to_run(fake_embedder, tmp_path):
    with pytest.raises(FileNotFoundError, match="src index"):
        open_index(fake_embedder, tmp_path / "missing", tmp_path / "missing.sqlite")
