import pytest

from src.models import Parent
from src.parent_store import ParentStore


def make_parent(pid: str) -> Parent:
    return Parent(pid, "doc", "Doc", "Doc", 0, f"text of {pid}", "doc.md")


def test_get_many_returns_requested_order():
    store = ParentStore()
    store.rebuild([make_parent("a"), make_parent("b"), make_parent("c")])
    assert [p.parent_id for p in store.get_many(["c", "a"])] == ["c", "a"]
    assert store.get_many(["b"])[0].text == "text of b"


def test_unknown_parent_raises():
    store = ParentStore()
    store.rebuild([make_parent("a")])
    with pytest.raises(KeyError, match="missing"):
        store.get_many(["a", "missing"])


def test_rebuild_replaces_old_rows():
    store = ParentStore()
    store.rebuild([make_parent("old")])
    store.rebuild([make_parent("new")])
    assert store.count() == 1
    with pytest.raises(KeyError):
        store.get_many(["old"])


def test_file_store_persists(tmp_path):
    path = tmp_path / "sub" / "parents.sqlite"
    store = ParentStore(path)
    store.rebuild([make_parent("a")])
    store.close()
    assert ParentStore(path).get_many(["a"])[0].parent_id == "a"
