"""Command line entry point.

    uv run python -m src index [--model minilm|mpnet|e5]
    uv run python -m src compare-models
    uv run python -m src compare-search
    uv run python -m src compare-rerank
    uv run python -m src search "<question>" [--mode dense|lexical|hybrid] [--no-rerank]
"""

import argparse
import json
import logging
import statistics
from collections import Counter
from dataclasses import asdict

from .config import (
    DEFAULT_MODEL_KEY,
    EMBEDDING_MODELS,
    EVALUATION_DIR,
    PARENT_DB_PATH,
    QDRANT_PATH,
    RERANK,
    RERANK_CANDIDATES,
    SEARCH_MODE,
    SEARCH_MODES,
    TOP_K,
)
from .embeddings import SentenceTransformerEmbedder
from .evaluation import load_cases, recall_at_k, reciprocal_rank
from .indexing import build_index, open_index
from .pipeline import filter_injected, search
from .reranker import CrossEncoderReranker, rerank


def cmd_index(args: argparse.Namespace) -> None:
    """Rebuild the persistent index and show what was stored."""

    spec = EMBEDDING_MODELS[args.model]
    embedder = SentenceTransformerEmbedder(spec)
    built = build_index(embedder, qdrant_path=QDRANT_PATH, parent_db_path=PARENT_DB_PATH)
    try:
        index, store = built.retriever.index, built.retriever.parents
        print(f"Model: {spec.name} @ {spec.revision[:8]} "
              f"(dim {embedder.dimension}, max {embedder.max_seq_length} tokens)")
        print(f"Parents (sections) in SQLite: {store.count()}  -> {PARENT_DB_PATH}")
        print(f"Children (chunks) in Qdrant:  {index.count()}  -> {QDRANT_PATH}")
        tokens = [embedder.count_tokens(c.embedding_text) for c in built.children]
        print(f"Tokens per chunk: min {min(tokens)}, median {statistics.median(tokens)}, max {max(tokens)}")
        flagged = [c.chunk_id for c in built.children if c.injection_detected]
        print(f"Injection scan: {len(flagged)} chunk(s) flagged and left out of parent text"
              + (f": {', '.join(flagged)}" if flagged else ""))
        print("Chunks per document:")
        for doc_id, n in sorted(Counter(c.document_id for c in built.children).items()):
            print(f"  {doc_id}: {n}")
        print("Sample child (Qdrant payload):")
        print(json.dumps(built.children[0].payload(), indent=2))
        print("Its parent (SQLite row):")
        print(json.dumps(asdict(store.get_many([built.children[0].parent_id])[0]), indent=2))
    finally:
        built.close()


def cmd_compare(args: argparse.Namespace) -> None:
    """Compare embedding models on the calibration set (never on the final set)."""

    cases = load_cases(EVALUATION_DIR / "calibration.json")
    answerable = [c for c in cases if not c.should_abstain]
    abstain = [c for c in cases if c.should_abstain]
    rows = []
    for key in args.models:
        spec = EMBEDDING_MODELS[key]
        embedder = SentenceTransformerEmbedder(spec, local_files_only=True)
        built = build_index(embedder)  # in memory
        try:
            per_case = {}
            for case in cases:
                # Model comparison is dense-only: it measures the embedding model itself.
                hits = built.retriever.search_children(case.question, args.top_k, mode="dense")
                per_case[case.id] = (hits, case)
            recall = statistics.mean(
                recall_at_k(per_case[c.id][0], c.expected_sources) for c in answerable
            )
            mrr = statistics.mean(
                reciprocal_rank(per_case[c.id][0], c.expected_sources) for c in answerable
            )
            min_supported = min(per_case[c.id][0][0].score for c in answerable)
            max_unsupported = max(per_case[c.id][0][0].score for c in abstain)
            rows.append((key, spec.name, recall, mrr, min_supported, max_unsupported))
            print(f"\n== {key}: {spec.name}")
            for case in cases:
                hits = per_case[case.id][0]
                label = "abstain" if case.should_abstain else ",".join(case.expected_sources)
                docs = ", ".join(f"{h.child.document_id}({h.score:.2f})" for h in hits)
                print(f"  {case.id} [{label}] -> {docs}")
        finally:
            built.close()

    print(f"\n| Model | recall@{args.top_k} | MRR@{args.top_k} | lowest top score, answerable | "
          "highest top score, must abstain | gap |")
    print("|---|---:|---:|---:|---:|---:|")
    for key, name, recall, mrr, lo, hi in rows:
        print(f"| `{name}` | {recall:.3f} | {mrr:.3f} | {lo:.3f} | {hi:.3f} | {lo - hi:+.3f} |")


def cmd_compare_search(args: argparse.Namespace) -> None:
    """Compare dense, BM25 and hybrid search on the calibration set (never on the final set)."""

    cases = load_cases(EVALUATION_DIR / "calibration.json")
    answerable = [c for c in cases if not c.should_abstain]
    abstain = [c for c in cases if c.should_abstain]
    spec = EMBEDDING_MODELS[DEFAULT_MODEL_KEY]
    built = build_index(SentenceTransformerEmbedder(spec, local_files_only=True))  # in memory
    rows = []
    try:
        for mode in args.modes:
            hits = {c.id: built.retriever.search_children(c.question, args.top_k, mode) for c in cases}
            # Evidence strength = best cosine among the top-k (what a threshold would see).
            best = {cid: max((h.cosine for h in hs), default=0.0) for cid, hs in hits.items()}
            recall = statistics.mean(recall_at_k(hits[c.id], c.expected_sources) for c in answerable)
            mrr = statistics.mean(reciprocal_rank(hits[c.id], c.expected_sources) for c in answerable)
            lo = min(best[c.id] for c in answerable)
            hi = max(best[c.id] for c in abstain)
            rows.append((mode, recall, mrr, lo, hi))
            print(f"\n== {mode}")
            for case in cases:
                label = "abstain" if case.should_abstain else ",".join(case.expected_sources)
                docs = ", ".join(f"{h.child.document_id}({h.cosine:.2f})" for h in hits[case.id])
                print(f"  {case.id} [{label}] -> {docs}")
    finally:
        built.close()

    print(f"\nModel: {spec.name}. Scores in brackets and below are cosine similarity.")
    print(f"| Search | recall@{args.top_k} | MRR@{args.top_k} | lowest best cosine, answerable | "
          "highest best cosine, must abstain | gap |")
    print("|---|---:|---:|---:|---:|---:|")
    for mode, recall, mrr, lo, hi in rows:
        print(f"| {mode} | {recall:.3f} | {mrr:.3f} | {lo:.3f} | {hi:.3f} | {lo - hi:+.3f} |")


def cmd_compare_rerank(args: argparse.Namespace) -> None:
    """Hybrid search with and without re-ranking, on calibration only."""

    cases = load_cases(EVALUATION_DIR / "calibration.json")
    answerable = [c for c in cases if not c.should_abstain]
    abstain = [c for c in cases if c.should_abstain]
    spec = EMBEDDING_MODELS[DEFAULT_MODEL_KEY]
    reranker = CrossEncoderReranker()
    built = build_index(SentenceTransformerEmbedder(spec, local_files_only=True))  # in memory
    try:
        plain = {c.id: filter_injected(built.retriever.search_children(c.question, args.top_k))[0]
                 for c in cases}
        wide = {c.id: filter_injected(built.retriever.search_children(c.question, args.candidates))[0]
                for c in cases}
        reranked = {c.id: rerank(c.question, wide[c.id], reranker, args.top_k) for c in cases}
    finally:
        built.close()

    for case in cases:
        label = "abstain" if case.should_abstain else ",".join(case.expected_sources)
        docs = ", ".join(f"{h.child.document_id}(r{h.rerank_score:.3f} c{h.cosine:.2f})"
                         for h in reranked[case.id])
        print(f"  {case.id} [{label}] -> {docs}")

    def best(hits, attr):
        return max((getattr(h, attr) for h in hits), default=0.0)

    print(f"\n| Pipeline | recall@{args.top_k} | MRR@{args.top_k} | evidence score | "
          "lowest best, answerable | highest best, must abstain | gap |")
    print("|---|---:|---:|---|---:|---:|---:|")
    for name, runs, attr in [
        ("hybrid", plain, "cosine"),
        (f"hybrid {args.candidates} -> re-rank -> {args.top_k}", reranked, "cosine"),
        (f"hybrid {args.candidates} -> re-rank -> {args.top_k}", reranked, "rerank_score"),
    ]:
        recall = statistics.mean(recall_at_k(runs[c.id], c.expected_sources) for c in answerable)
        mrr = statistics.mean(reciprocal_rank(runs[c.id], c.expected_sources) for c in answerable)
        lo = min(best(runs[c.id], attr) for c in answerable)
        hi = max(best(runs[c.id], attr) for c in abstain)
        print(f"| {name} | {recall:.3f} | {mrr:.3f} | {attr} | {lo:.3f} | {hi:.3f} | {lo - hi:+.3f} |")


def cmd_search(args: argparse.Namespace) -> None:
    """Run steps 1-2 (input guard, search) on one question against the stored index."""

    spec = EMBEDDING_MODELS[DEFAULT_MODEL_KEY]  # must match the model the index was built with
    retriever = open_index(
        SentenceTransformerEmbedder(spec, local_files_only=True), QDRANT_PATH, PARENT_DB_PATH
    )
    try:
        reranker = CrossEncoderReranker() if args.rerank else None
        result = search(args.question, retriever, args.top_k, args.mode, reranker)
        guard = result.guard
        redacted = ", ".join(guard.redactions) or "none"
        print(f"Guard: {guard.status.value}  redacted: {redacted}")
        if not result.searched:
            print(f"Reply (no search): {guard.reply}")
            return
        print(f"Question sent to search: {guard.question}")
        print(f"Search mode: {args.mode}  (rank score: "
              f"{ {'dense': 'cosine', 'lexical': 'BM25', 'hybrid': 'RRF'}[args.mode] })")
        print(f"Re-ranking: {'on, ' + str(RERANK_CANDIDATES) + ' candidates' if reranker else 'off'}")
        for rank, hit in enumerate(result.hits, 1):
            rr = f"rerank {hit.rerank_score:.3f}  " if hit.rerank_score is not None else ""
            print(f"{rank}. {rr}score {hit.score:.3f}  cosine {hit.cosine:.3f}  "
                  f"{hit.child.chunk_id}  ({hit.child.heading_path})")
        for hit in result.blocked:
            print(f"BLOCKED (prompt injection): {hit.child.chunk_id}  cosine {hit.cosine:.3f}")
    finally:
        retriever.index.close()
        retriever.parents.close()


def main() -> None:
    parser = argparse.ArgumentParser(prog="python -m src")
    sub = parser.add_subparsers(required=True)

    p_index = sub.add_parser("index", help="Rebuild Qdrant + SQLite from the documents")
    p_index.add_argument("--model", choices=EMBEDDING_MODELS, default=DEFAULT_MODEL_KEY)
    p_index.set_defaults(func=cmd_index)

    p_cmp = sub.add_parser("compare-models", help="Compare embedding models on calibration")
    p_cmp.add_argument("--models", nargs="+", choices=EMBEDDING_MODELS, default=list(EMBEDDING_MODELS))
    p_cmp.add_argument("--top-k", type=int, default=TOP_K)
    p_cmp.set_defaults(func=cmd_compare)

    p_cs = sub.add_parser("compare-search", help="Compare dense, BM25 and hybrid on calibration")
    p_cs.add_argument("--modes", nargs="+", choices=SEARCH_MODES, default=list(SEARCH_MODES))
    p_cs.add_argument("--top-k", type=int, default=TOP_K)
    p_cs.set_defaults(func=cmd_compare_search)

    p_cr = sub.add_parser("compare-rerank", help="Hybrid with vs. without re-ranking on calibration")
    p_cr.add_argument("--top-k", type=int, default=TOP_K)
    p_cr.add_argument("--candidates", type=int, default=RERANK_CANDIDATES)
    p_cr.set_defaults(func=cmd_compare_rerank)

    p_search = sub.add_parser("search", help="Input guard + search for one question")
    p_search.add_argument("question")
    p_search.add_argument("--top-k", type=int, default=TOP_K)
    p_search.add_argument("--mode", choices=SEARCH_MODES, default=SEARCH_MODE)
    p_search.add_argument("--rerank", action=argparse.BooleanOptionalAction, default=RERANK,
                          help="cross-encoder re-ranking (default on; --no-rerank to skip)")
    p_search.set_defaults(func=cmd_search)

    logging.basicConfig(level=logging.WARNING, format="%(levelname)s %(name)s: %(message)s")
    args = parser.parse_args()
    args.func(args)


if __name__ == "__main__":
    main()
