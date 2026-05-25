"""Tests for the report contract required by the project brief."""

from pathlib import Path

from solution.rag_project.evaluation import evaluate, load_cases, render_report
from solution.rag_project.pipeline import RAGPipeline


def test_evaluation_retains_each_case_and_required_report_sections(
    smoke_pipeline: RAGPipeline,
) -> None:
    """Report generation should expose results even when a baseline misses."""

    cases = load_cases(
        Path(__file__).parents[2] / "data" / "evaluation" / "questions.json"
    )
    summary = evaluate(smoke_pipeline, cases)
    report = render_report(smoke_pipeline, summary)

    assert len(summary.rows) == len(cases)
    assert "## Failure And Fragility Analysis" in report
    assert "## Threshold Decision" in report
    assert "## Prioritized Recommendations" in report
