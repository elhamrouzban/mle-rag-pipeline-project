"""Command-line entry points for building, querying, and evaluating the solution."""

from dataclasses import replace
import json
from pathlib import Path

import click

from .config import Settings
from .embeddings import HashEmbedder
from .evaluation import write_report
from .pipeline import RAGPipeline


def build_pipeline(hash_smoke: bool, min_score: float | None) -> RAGPipeline:
    """Build the default semantic pipeline or a clearly labeled smoke variant."""

    settings = Settings.from_env()
    if min_score is not None:
        settings = replace(settings, min_score=min_score)
    if hash_smoke:
        settings = replace(settings, embedding_model="hash-smoke-test-only")
        return RAGPipeline(settings, embedder=HashEmbedder())
    return RAGPipeline(settings)


@click.group()
@click.option(
    "--hash-smoke",
    is_flag=True,
    help="Use a deterministic lexical encoder for quick tests, not final results.",
)
@click.option("--min-score", type=float, help="Override the evidence threshold.")
@click.pass_context
def main(context: click.Context, hash_smoke: bool, min_score: float | None) -> None:
    """Run the Northstar RAG reference implementation."""

    context.obj = build_pipeline(hash_smoke, min_score)


@main.command()
@click.pass_obj
def index(pipeline: RAGPipeline) -> None:
    """Print the index configuration after rebuilding source chunks."""

    click.echo(
        f"Indexed {len(pipeline.chunks)} chunks with "
        f"{pipeline.settings.embedding_model} in Qdrant local mode."
    )


@main.command()
@click.argument("question")
@click.pass_obj
def ask(pipeline: RAGPipeline, question: str) -> None:
    """Answer one question and expose citations and safety outcomes."""

    result = pipeline.answer(question)
    click.echo(json.dumps(result.model_dump(mode="json"), indent=2))


@main.command()
@click.option(
    "--output",
    type=click.Path(path_type=Path),
    default=Path("solution/reports/reference_evaluation.md"),
    show_default=True,
)
@click.pass_obj
def evaluate(pipeline: RAGPipeline, output: Path) -> None:
    """Run the complete labeled benchmark and write an evaluation report."""

    summary = write_report(pipeline, output)
    click.echo(f"Wrote evaluation report to {output}")
    click.echo(
        "recall@k="
        f"{summary.retrieval_recall_at_k:.3f} "
        f"faithfulness={summary.faithfulness:.3f} "
        f"decision_accuracy={summary.abstention_accuracy:.3f}"
    )


if __name__ == "__main__":
    main()
