import re

import pytest

from src.config import KNOWLEDGE_BASE_DIR
from src.ingestion import (
    Document,
    chunk_corpus,
    chunk_document,
    load_documents,
    split_long_paragraph,
    split_sections,
    split_sentences,
    word_count,
)


@pytest.fixture(scope="module")
def corpus():
    return chunk_corpus(load_documents(KNOWLEDGE_BASE_DIR), max_tokens=200)


def test_corpus_has_10_parents_and_22_children(corpus):
    parents, children = corpus
    assert len(parents) == 10
    assert len(children) == 22


def test_child_metadata_is_complete_and_consistent(corpus):
    parents, children = corpus
    parent_ids = {p.parent_id for p in parents}
    for child in children:
        assert re.fullmatch(rf"{child.document_id}-s\d+-p\d+-\d+", child.chunk_id)
        assert child.parent_id in parent_ids
        assert child.chunk_id.startswith(child.parent_id + "-")
        assert child.heading_path == child.title  # one heading per document here
        assert (child.part, child.parts_total) == (0, 1)  # no paragraph is too long
        assert child.source_path.endswith(f"{child.document_id}.md")
        assert child.text and child.title


def test_parent_contains_all_its_clean_children_in_order(corpus):
    parents, children = corpus
    for parent in parents:
        own = [c for c in children if c.parent_id == parent.parent_id]
        clean = [c for c in own if not c.injection_detected]
        assert parent.text == "\n\n".join(c.text for c in clean)
        assert parent.quarantined_paragraphs == len(own) - len(clean)
        assert [c.paragraph_index for c in own] == list(range(len(own)))


def test_chunk_index_runs_through_each_document(corpus):
    _, children = corpus
    for doc_id in {c.document_id for c in children}:
        indices = [c.chunk_index for c in children if c.document_id == doc_id]
        assert indices == list(range(len(indices)))


def test_embedding_text_starts_with_heading(corpus):
    _, children = corpus
    child = next(c for c in children if c.document_id == "billing-refunds")
    assert child.embedding_text.startswith("Refunds And Duplicate Payments\n")


def test_billing_first_paragraph_keeps_rule_and_condition_together(corpus):
    """The split our semantic-chunking test got wrong (see CHALLENGES.md)."""

    _, children = corpus
    first = next(c for c in children if c.chunk_id == "billing-refunds-s0-p0-0")
    assert "refunds duplicate payments" in first.text
    assert "within 30 calendar days" in first.text


def test_nested_headings_become_separate_sections():
    doc = Document(
        document_id="guide",
        title="Guide",
        text="# Guide\n\nIntro text.\n\n## Claims\n\nFirst rule.\n\nSecond rule.",
        source_path="guide.md",
    )
    parents, children = chunk_document(doc, max_tokens=200)
    assert [p.heading_path for p in parents] == ["Guide", "Guide > Claims"]
    assert [c.chunk_id for c in children] == ["guide-s0-p0-0", "guide-s1-p0-0", "guide-s1-p1-0"]
    assert [c.chunk_index for c in children] == [0, 1, 2]


def test_heading_with_no_body_creates_no_section():
    sections = split_sections("# Title\n## Empty\n## Full\n\nText.")
    assert sections == [("Title > Full", ["Text."])]


def test_long_paragraph_splits_only_at_sentence_boundaries():
    paragraph = " ".join(f"Sentence number {i} has exactly seven words." for i in range(10))
    parts = split_long_paragraph("Heading", paragraph, max_tokens=20, count_tokens=word_count)

    assert len(parts) > 1
    sentences = split_sentences(paragraph)
    for part in parts:
        assert part.endswith(".")
        assert all(s in sentences for s in split_sentences(part))  # no sentence was cut
        assert word_count(f"Heading\n{part}") <= 20
    # consecutive parts share one sentence (overlap)
    for left, right in zip(parts, parts[1:]):
        assert split_sentences(left)[-1] == split_sentences(right)[0]
    # nothing lost
    covered = {s for part in parts for s in split_sentences(part)}
    assert covered == set(sentences)


def test_split_parts_share_parent_and_count_parts():
    long_para = " ".join(f"Rule {i} applies to every claim." for i in range(12))
    doc = Document("policy", "Policy", f"# Policy\n\n{long_para}\n\nShort one.", "policy.md")
    _, children = chunk_document(doc, max_tokens=15)
    split = [c for c in children if c.paragraph_index == 0]
    assert len(split) > 1
    assert {c.parent_id for c in split} == {"policy-s0"}
    assert [c.part for c in split] == list(range(len(split)))
    assert {c.parts_total for c in split} == {len(split)}


def test_sentence_longer_than_limit_is_kept_whole_with_warning():
    sentence = "This single sentence is far too long for the tiny limit we set here."
    with pytest.warns(UserWarning, match="kept whole"):
        parts = split_long_paragraph("H", sentence + " Short.", max_tokens=5, count_tokens=word_count)
    assert parts[0] == sentence


def test_document_without_title_is_rejected(tmp_path):
    (tmp_path / "bad.md").write_text("No heading here.\n")
    with pytest.raises(ValueError, match="expected a '# Title'"):
        load_documents(tmp_path)
