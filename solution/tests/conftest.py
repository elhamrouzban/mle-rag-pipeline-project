"""Shared lightweight pipeline fixtures for behavioral tests."""

from dataclasses import replace
from pathlib import Path

import pytest

from solution.rag_project.config import Settings
from solution.rag_project.embeddings import HashEmbedder
from solution.rag_project.generation import DryRunGenerator
from solution.rag_project.pipeline import RAGPipeline


@pytest.fixture
def smoke_pipeline() -> RAGPipeline:
    """Build an in-memory pipeline without downloading the dense model."""

    settings = replace(
        Settings.from_env(project_root=Path(__file__).parents[2]),
        embedding_model="hash-smoke-test-only",
        # Lexical smoke scores are not calibrated to the dense baseline threshold.
        min_score=0.35,
    )
    return RAGPipeline(settings, embedder=HashEmbedder(), generator=DryRunGenerator())
