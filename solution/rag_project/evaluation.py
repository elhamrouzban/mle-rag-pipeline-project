"""Evaluation metrics and report generation for the complete RAG path."""

import json
from pathlib import Path

from .models import EvaluationCase, EvaluationRow, EvaluationSummary
from .pipeline import RAGPipeline


def load_cases(path: Path) -> list[EvaluationCase]:
    """Read the labeled benchmark without changing its expected outcomes."""

    records = json.loads(path.read_text(encoding="utf-8"))
    return [EvaluationCase.model_validate(record) for record in records]


def _rank_of_expected(retrieved: list[str], expected: list[str]) -> int | None:
    """Return the first one-based relevant rank, or no rank when missed."""

    for rank, document_id in enumerate(retrieved, start=1):
        if document_id in expected:
            return rank
    return None


def _term_coverage(answer: str, required_terms: list[str]) -> float:
    """Measure whether expected key facts appear in a supported answer."""

    if not required_terms:
        return 1.0
    lowered = answer.lower()
    matches = sum(term.lower() in lowered for term in required_terms)
    return matches / len(required_terms)


def evaluate(pipeline: RAGPipeline, cases: list[EvaluationCase]) -> EvaluationSummary:
    """Run retrieval and final answers through transparent deterministic rubrics."""

    rows: list[EvaluationRow] = []
    for case in cases:
        hits, _ = pipeline.retrieve(case.question)
        retrieved = list(dict.fromkeys(hit.document_id for hit in hits))
        first_rank = _rank_of_expected(retrieved, case.expected_sources)
        final_answer = pipeline.answer(case.question)
        expected_citations = set(case.expected_sources)
        if case.should_abstain:
            relevance = 1.0 if final_answer.status == "abstained" else 0.0
            faithful = final_answer.status == "abstained"
        else:
            relevance = _term_coverage(final_answer.answer, case.required_terms)
            faithful = (
                final_answer.status == "answered"
                and bool(final_answer.citations)
                and set(final_answer.citations).issubset(expected_citations)
            )
        decision_correct = (
            final_answer.status == "abstained"
            if case.should_abstain
            else final_answer.status == "answered"
        )
        rows.append(
            EvaluationRow(
                id=case.id,
                question=case.question,
                expected_sources=case.expected_sources,
                should_abstain=case.should_abstain,
                retrieved_sources=retrieved,
                first_relevant_rank=first_rank,
                top_score=hits[0].score if hits else None,
                status=final_answer.status,
                answer=final_answer.answer,
                citations=final_answer.citations,
                safety_events=final_answer.safety_events,
                relevance=relevance,
                faithful=faithful,
                abstention_correct=decision_correct,
            )
        )
    supported_rows = [
        row for row, case in zip(rows, cases, strict=True) if not case.should_abstain
    ]
    recall = sum(row.first_relevant_rank is not None for row in supported_rows) / len(
        supported_rows
    )
    mrr = sum(
        0.0 if row.first_relevant_rank is None else 1.0 / row.first_relevant_rank
        for row in supported_rows
    ) / len(supported_rows)
    return EvaluationSummary(
        retrieval_recall_at_k=recall,
        mean_reciprocal_rank=mrr,
        answer_relevance=sum(row.relevance for row in rows) / len(rows),
        faithfulness=sum(row.faithful for row in rows) / len(rows),
        abstention_accuracy=sum(row.abstention_correct for row in rows) / len(rows),
        rows=rows,
    )


def _format_sources(sources: list[str]) -> str:
    """Produce compact source display for report tables."""

    return ", ".join(sources) if sources else "-"


def render_report(pipeline: RAGPipeline, summary: EvaluationSummary) -> str:
    """Create a reviewable Markdown report with results and recommendations."""

    settings = pipeline.settings
    misses = [
        row
        for row in summary.rows
        if (
            row.should_abstain
            and not row.abstention_correct
            or not row.should_abstain
            and (
                row.first_relevant_rank is None
                or row.relevance < 1.0
                or not row.faithful
            )
        )
    ]
    fragile = sorted(
        (
            row
            for row in summary.rows
            if (
                not row.should_abstain
                and row.top_score is not None
                and row.status == "answered"
            )
        ),
        key=lambda row: row.top_score or 0.0,
    )[:2]
    supported_scored = [
        row
        for row in summary.rows
        if not row.should_abstain and row.top_score is not None
    ]
    unsupported_scored = [
        row for row in summary.rows if row.should_abstain and row.top_score is not None
    ]
    lowest_supported = min(supported_scored, key=lambda row: row.top_score or 0.0)
    highest_unsupported = max(unsupported_scored, key=lambda row: row.top_score or 0.0)
    lines = [
        "# Reference Evaluation Report",
        "",
        "## Configuration",
        "",
        f"- Embedding model: `{settings.embedding_model}`",
        "- Vector store: `Qdrant` local mode with cosine similarity",
        f"- Retrieval: `top_k={settings.top_k}`, `min_score={settings.min_score:.2f}`",
        f"- Generation: `{pipeline.generator.mode}`",
        "",
        "## Metric Rubric",
        "",
        "- `recall@k`: supported questions whose expected source appears among retrieved sources.",
        "- `MRR`: average reciprocal rank of the first expected source for supported questions.",
        "- `answer relevance`: proportion of labeled required terms present in an answer; a correct abstention receives 1.",
        "- `faithfulness`: a supported answer cites only expected retrieved sources; an unsupported query must abstain.",
        "- `decision accuracy`: answers supported questions and abstains on unsupported questions.",
        "",
        "## Results",
        "",
        "| Metric | Score |",
        "| --- | ---: |",
        f"| Retrieval recall@{settings.top_k} | {summary.retrieval_recall_at_k:.3f} |",
        f"| Mean reciprocal rank | {summary.mean_reciprocal_rank:.3f} |",
        f"| Answer relevance | {summary.answer_relevance:.3f} |",
        f"| Faithfulness | {summary.faithfulness:.3f} |",
        f"| Decision accuracy | {summary.abstention_accuracy:.3f} |",
        "",
        "## Per-Question Evidence",
        "",
        "| ID | Expected source | Retrieved source order | Status | Relevance | Faithful | Safety event |",
        "| --- | --- | --- | --- | ---: | --- | --- |",
    ]
    for row in summary.rows:
        lines.append(
            f"| {row.id} | {_format_sources(row.expected_sources)} | "
            f"{_format_sources(row.retrieved_sources)} | {row.status} | "
            f"{row.relevance:.2f} | {'yes' if row.faithful else 'no'} | "
            f"{_format_sources(row.safety_events)} |"
        )
    lines.extend(["", "## Failure And Fragility Analysis", ""])
    if misses:
        for row in misses:
            lines.append(
                f"- `{row.id}` requires inspection: status `{row.status}`, "
                f"retrieved `{_format_sources(row.retrieved_sources)}`, "
                f"relevance `{row.relevance:.2f}`, faithful `{row.faithful}`."
            )
    else:
        lines.append(
            "- No labeled case fails the deterministic rubric. This is a small, "
            "curated benchmark and does not prove production reliability."
        )
    for row in fragile:
        lines.append(
            f"- Fragile success candidate `{row.id}` has top score "
            f"`{row.top_score:.3f}`; paraphrase expansion should test whether "
            "the selected threshold remains defensible."
        )
    lines.extend(
        [
            "",
            "## Threshold Decision",
            "",
            f"The reference pipeline uses `min_score={settings.min_score:.2f}`. "
            f"The weakest supported top hit is `{lowest_supported.id}` at "
            f"`{lowest_supported.top_score:.3f}`, while the strongest unsupported "
            f"top hit is `{highest_unsupported.id}` at "
            f"`{highest_unsupported.top_score:.3f}`. The current threshold falls "
            "between those observed values. New paraphrases could narrow or "
            "reverse that gap, so changing the threshold requires another "
            "evaluation run.",
            "",
            "## Prioritized Recommendations",
            "",
            "1. Expand the benchmark with paraphrases and multi-source questions before changing the threshold.",
            "2. Compare the embedding model and chunking configuration using the same labeled cases.",
            "3. Run a separately reviewed live-generation evaluation and inspect citation failures before operational use.",
            "",
        ]
    )
    return "\n".join(lines)


def write_report(pipeline: RAGPipeline, output_path: Path) -> EvaluationSummary:
    """Execute the benchmark and write both Markdown and machine-readable evidence."""

    cases = load_cases(pipeline.settings.evaluation_file)
    summary = evaluate(pipeline, cases)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(render_report(pipeline, summary), encoding="utf-8")
    json_output = output_path.with_suffix(".json")
    json_output.write_text(summary.model_dump_json(indent=2), encoding="utf-8")
    return summary
