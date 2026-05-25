"""Tests for source loading, chunk metadata, and evidence isolation."""

from pathlib import Path

from solution.rag_project.documents import chunk_documents, load_documents
from solution.rag_project.safety import unsafe_instruction


def test_chunks_keep_source_identity_and_isolate_malicious_example() -> None:
    """Security example text should be filterable without removing its policy."""

    data_dir = Path(__file__).parents[2] / "data" / "knowledge_base"
    chunks = chunk_documents(load_documents(data_dir))
    safety_chunks = [
        chunk for chunk in chunks if chunk.document_id == "retrieved-content-safety"
    ]

    assert len(safety_chunks) == 3
    assert all(
        chunk.chunk_id.startswith("retrieved-content-safety-")
        for chunk in safety_chunks
    )
    assert sum(unsafe_instruction(chunk.text) for chunk in safety_chunks) == 1
