"""Command line entry point.

    uv run python -m src index [--model minilm|mpnet|e5]
    uv run python -m src compare-models
    uv run python -m src compare-search
    uv run python -m src compare-rerank
    uv run python -m src calibrate-evidence
    uv run python -m src check-probes
    uv run python -m src calibrate [--providers extractive ollama]
    uv run python -m src evaluate [--providers extractive ollama]
    uv run python -m src ask "<question>" [--extractive] [--provider ollama]
    uv run python -m src search "<question>" [--mode dense|lexical|hybrid] [--no-rerank]
"""

import argparse
import json
import logging
import statistics
import subprocess
from collections import Counter
from dataclasses import asdict
from datetime import datetime

from .config import (
    DEFAULT_MODEL_KEY,
    EMBEDDING_MODELS,
    EVALUATION_DIR,
    EVIDENCE_MIN_COSINE,
    EVIDENCE_MIN_RERANK,
    PARENT_DB_PATH,
    PROBES_PATH,
    PROJECT_ROOT,
    QDRANT_PATH,
    RERANK,
    RERANK_CANDIDATES,
    SEARCH_MODE,
    SEARCH_MODES,
    TOP_K,
)
from .embeddings import SentenceTransformerEmbedder
from .evaluation import load_cases, recall_at_k, reciprocal_rank, score_case, summarize
from .evidence import best_scores, midpoint_threshold
from .indexing import build_index, open_index
from .generation import ExtractiveGenerator
from .llm import llm_from_env
from .pipeline import answer, filter_injected, search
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


def _run_pipeline(cases, min_cosine=0.0, min_rerank=0.0):
    """Full steps 1-5 (re-ranking on) for each case, on an in-memory index."""

    spec = EMBEDDING_MODELS[DEFAULT_MODEL_KEY]
    reranker = CrossEncoderReranker()
    built = build_index(SentenceTransformerEmbedder(spec, local_files_only=True))
    try:
        return {c.id: search(c.question, built.retriever, reranker=reranker,
                             min_cosine=min_cosine, min_rerank=min_rerank) for c in cases}
    finally:
        built.close()


def cmd_calibrate_evidence(args: argparse.Namespace) -> None:
    """Choose the step-5 thresholds on calibration.json only (midpoint rule)."""

    cases = load_cases(EVALUATION_DIR / "calibration.json")
    results = _run_pipeline(cases)
    best = {cid: best_scores(r.hits) for cid, r in results.items()}
    print("| Case | Must abstain | Best cosine | Best re-rank |\n|---|---|---:|---:|")
    for c in cases:
        cos, rr = best[c.id]
        print(f"| {c.id} | {c.should_abstain} | {cos:.3f} | {rr:.3f} |")
    answerable = [c.id for c in cases if not c.should_abstain]
    abstain = [c.id for c in cases if c.should_abstain]
    for i, name in enumerate(("cosine", "re-rank")):
        t = midpoint_threshold([best[c][i] for c in answerable], [best[c][i] for c in abstain])
        print(f"Threshold {name}: {t}  (weakest answerable "
              f"{min(best[c][i] for c in answerable):.3f}, strongest abstain "
              f"{max(best[c][i] for c in abstain):.3f})")
    print("Freeze these values in src/config.py before running questions.json.")


def cmd_check_probes(args: argparse.Namespace) -> None:
    """Diagnosis on our own probe questions with the frozen thresholds (no tuning)."""

    cases = load_cases(PROBES_PATH)
    results = _run_pipeline(cases, EVIDENCE_MIN_COSINE, EVIDENCE_MIN_RERANK)
    print(f"Thresholds: cosine {EVIDENCE_MIN_COSINE}, re-rank {EVIDENCE_MIN_RERANK}")
    print("| Probe | Question | Expected | Decision | Top document | Best cosine | Best re-rank | OK |")
    print("|---|---|---|---|---|---:|---:|---|")
    right = {True: 0, False: 0}
    for c in cases:
        r = results[c.id]
        ev = r.evidence
        answered = ev.enough
        ok = answered != c.should_abstain and (
            c.should_abstain or r.hits[0].child.document_id in c.expected_sources)
        right[c.should_abstain] += ok
        top = r.hits[0].child.document_id if r.hits else "-"
        expected = "abstain" if c.should_abstain else ",".join(c.expected_sources)
        print(f"| {c.id} | {c.question} | {expected} | {ev.status.value} | {top} | "
              f"{ev.best_cosine:.3f} | {ev.best_rerank:.3f} | {'yes' if ok else 'NO'} |")
    n_ans = sum(not c.should_abstain for c in cases)
    n_abs = len(cases) - n_ans
    print(f"\nAnswerable answered from the right document: {right[False]}/{n_ans}")
    print(f"Must-abstain abstained: {right[True]}/{n_abs}")


def _fmt(value) -> str:
    if value is None:
        return "-"
    if isinstance(value, bool):
        return "yes" if value else "NO"
    return f"{value:.3f}"


def _run_modes(cases, retriever, embedder, reranker, providers):
    """Full pipeline on every case, once per generation mode: [(mode, rows, summary)]."""

    extractive = ExtractiveGenerator(embedder)
    runs = []
    for name in providers:
        generator = extractive if name == "extractive" else llm_from_env(name)
        if generator is None:
            runs.append((f"{name}: skipped (no API key in .env)", [], None))
            continue
        rows = [score_case(c, answer(c.question, retriever, generator, reranker=reranker,
                                     fallback=extractive), TOP_K) for c in cases]
        runs.append((generator.mode, rows, summarize(rows)))
    return runs


def _result_tables(runs) -> list[str]:
    """Per-question table per mode, then one summary table (markdown lines)."""

    out = []
    for mode, rows, _ in runs:
        out += [f"### {mode}", ""]
        if not rows:
            continue
        out += ["| Case | Expected | Status | Mode used | Retrieved | Decision | Recall | RR | "
                "Relevance | Citation | Literal support | Answer |",
                "|---|---|---|---|---|---|---:|---:|---:|---|---|---|"]
        for r in rows:
            a = r.answer
            expected = "abstain" if r.case.should_abstain else ",".join(r.case.expected_sources)
            text = a.text.replace("|", "\\|").replace("\n", " ")
            out.append(
                f"| {r.case.id} | {expected} | {a.status}{' (' + a.reason + ')' if a.reason else ''} | "
                f"{a.mode or '-'} | {', '.join(a.retrieved[:TOP_K]) or '-'} | "
                f"{_fmt(r.decision_correct)} | {_fmt(r.recall)} | {_fmt(r.reciprocal_rank)} | "
                f"{_fmt(r.relevance)} | {_fmt(r.citation_correct)} | {_fmt(r.faithful)} | {text} |")
        out.append("")
    out += ["## Summary", "",
            "| Generation | Decision accuracy | Answered when supported | Abstained when unsupported | "
            f"recall@{TOP_K} | MRR@{TOP_K} | Answer relevance | Citation correctness | Faithfulness (literal) |",
            "|---|---:|---:|---:|---:|---:|---:|---:|---|"]
    for mode, rows, s in runs:
        if s is None:
            continue
        faith = (_fmt(s.faithfulness) if s.faithfulness is not None
                 else f"manual review ({s.needs_review} answers)")
        out.append(f"| {mode} | {_fmt(s.decision_accuracy)} | {_fmt(s.answered_when_supported)} | "
                   f"{_fmt(s.abstained_when_unsupported)} | {_fmt(s.recall)} | {_fmt(s.mrr)} | "
                   f"{_fmt(s.relevance)} | {_fmt(s.citation_correctness)} | {faith} |")
    return out


def cmd_calibrate(args: argparse.Namespace) -> None:
    """Phase 4: score settings on calibration.json only and write the evidence."""

    cases = load_cases(EVALUATION_DIR / "calibration.json")
    answerable = [c for c in cases if not c.should_abstain]
    abstain = [c for c in cases if c.should_abstain]
    embedder = SentenceTransformerEmbedder(EMBEDDING_MODELS[DEFAULT_MODEL_KEY], local_files_only=True)
    reranker = CrossEncoderReranker()
    built = build_index(embedder)  # in memory, same documents and settings as storage/
    out = ["# Calibration results (calibration.json only)", "",
           "Written by `uv run python -m src calibrate`. questions.json was not run.", ""]
    try:
        # A. top_k sweep: retrieval quality and score gap at each k (thresholds off).
        out += ["## A. top_k sweep (search, safety filter, re-ranking; no threshold)", "",
                "| top_k | recall@k | MRR@k | cosine: weakest answerable / strongest abstain | "
                "midpoint | re-rank: weakest answerable / strongest abstain | midpoint |",
                "|---:|---:|---:|---|---:|---|---:|"]
        for k in args.top_ks:
            runs = {c.id: search(c.question, built.retriever, top_k=k, reranker=reranker,
                                 min_cosine=0.0, min_rerank=0.0) for c in cases}
            best = {cid: best_scores(r.hits) for cid, r in runs.items()}
            recall = statistics.mean(recall_at_k(runs[c.id].hits, c.expected_sources) for c in answerable)
            mrr = statistics.mean(reciprocal_rank(runs[c.id].hits, c.expected_sources) for c in answerable)
            cells = []
            for i in (0, 1):
                lo = min(best[c.id][i] for c in answerable)
                hi = max(best[c.id][i] for c in abstain)
                try:
                    mid = f"{midpoint_threshold([lo], [hi]):.3f}"
                except ValueError:
                    mid = "no gap"
                cells += [f"{lo:.3f} / {hi:.3f}", mid]
            out.append(f"| {k} | {recall:.3f} | {mrr:.3f} | {' | '.join(cells)} |")

        # B. Full pipeline with the frozen settings, per generation mode.
        out += ["", f"## B. Full pipeline, frozen settings (top_k {TOP_K}, thresholds cosine "
                f"{EVIDENCE_MIN_COSINE} / re-rank {EVIDENCE_MIN_RERANK})", ""]
        runs = _run_modes(cases, built.retriever, embedder, reranker, args.providers)
        out += _result_tables(runs)
    finally:
        built.close()

    text = "\n".join(out) + "\n"
    print(text)
    if args.write:
        path = PROJECT_ROOT / "reports" / "calibration.md"
        path.parent.mkdir(exist_ok=True)
        path.write_text(text, encoding="utf-8")
        print(f"Written to {path.relative_to(PROJECT_ROOT)}")


def cmd_evaluate(args: argparse.Namespace) -> None:
    """Phase 5: run questions.json ONCE with the frozen settings and save everything."""

    answers_path = PROJECT_ROOT / "reports" / "evaluation_answers.json"
    if answers_path.exists() and not args.force:
        raise SystemExit(f"{answers_path.relative_to(PROJECT_ROOT)} exists: the final set was "
                         "already run. Settings are frozen; do not re-run to tune (use --force "
                         "only to reproduce, and say so in the report).")
    commit = subprocess.run(["git", "rev-parse", "--short", "HEAD"], capture_output=True,
                            text=True, cwd=PROJECT_ROOT).stdout.strip() or "unknown"
    started = datetime.now().isoformat(timespec="seconds")
    cases = load_cases(EVALUATION_DIR / "questions.json")
    embedder = SentenceTransformerEmbedder(EMBEDDING_MODELS[DEFAULT_MODEL_KEY], local_files_only=True)
    reranker = CrossEncoderReranker()
    built = build_index(embedder)  # in memory, rebuilt from the documents
    try:
        runs = _run_modes(cases, built.retriever, embedder, reranker, args.providers)
    finally:
        built.close()

    header = ["# Final evaluation results (questions.json)", "",
              f"Run once on {started}, code commit `{commit}`, with the settings frozen in Phase 4 "
              f"(top_k {TOP_K}, thresholds cosine {EVIDENCE_MIN_COSINE} / re-rank "
              f"{EVIDENCE_MIN_RERANK}). Written by `uv run python -m src evaluate`.", ""]
    text = "\n".join(header + _result_tables(runs)) + "\n"
    answers_path.parent.mkdir(exist_ok=True)
    (PROJECT_ROOT / "reports" / "evaluation_results.md").write_text(text, encoding="utf-8")
    raw = {"run_at": started, "commit": commit, "modes": [
        {"mode": mode, "answers": [
            {"id": r.case.id, "question": r.case.question, "status": r.answer.status,
             "reason": r.answer.reason, "mode_used": r.answer.mode, "text": r.answer.text,
             "citations": r.answer.citations, "retrieved": r.answer.retrieved,
             "evidence": [asdict(e) for e in r.answer.evidence]}
            for r in rows]}
        for mode, rows, _ in runs]}
    answers_path.write_text(json.dumps(raw, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(text)
    print("Written to reports/evaluation_results.md and reports/evaluation_answers.json")


def cmd_ask(args: argparse.Namespace) -> None:
    """Answer one question with citations, or abstain (full pipeline)."""

    embedder = SentenceTransformerEmbedder(EMBEDDING_MODELS[DEFAULT_MODEL_KEY], local_files_only=True)
    retriever = open_index(embedder, QDRANT_PATH, PARENT_DB_PATH)
    try:
        extractive = ExtractiveGenerator(embedder)
        llm = None if args.extractive else llm_from_env(args.provider)
        generator = llm or extractive
        reranker = CrossEncoderReranker() if RERANK else None
        result = answer(args.question, retriever, generator, reranker=reranker, fallback=extractive)
        print(f"Mode: {result.mode or '-'}  Status: {result.status}"
              + (f"  Reason: {result.reason}" if result.reason else ""))
        if result.evidence_ids:
            print(f"Evidence: {', '.join(result.evidence_ids)}")
        print(f"\n{result.text}")
    finally:
        retriever.index.close()
        retriever.parents.close()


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
        ev = result.evidence
        print(f"Evidence: {ev.status.value}  (best cosine {ev.best_cosine or 0:.3f} vs "
              f"{EVIDENCE_MIN_COSINE}, best re-rank {ev.best_rerank or 0:.3f} vs {EVIDENCE_MIN_RERANK})")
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

    p_ce = sub.add_parser("calibrate-evidence", help="Choose step-5 thresholds on calibration")
    p_ce.set_defaults(func=cmd_calibrate_evidence)

    p_pr = sub.add_parser("check-probes", help="Run own probe questions with frozen thresholds")
    p_pr.set_defaults(func=cmd_check_probes)

    p_cal = sub.add_parser("calibrate", help="Phase 4: score settings on calibration only")
    p_cal.add_argument("--top-ks", nargs="+", type=int, default=[1, 3, 5])
    p_cal.add_argument("--providers", nargs="+", default=["extractive", "ollama"],
                       help="'extractive' and/or LLM providers from src/llm.py")
    p_cal.add_argument("--no-write", dest="write", action="store_false",
                       help="print only; do not write reports/calibration.md")
    p_cal.set_defaults(func=cmd_calibrate)

    p_ev = sub.add_parser("evaluate", help="Phase 5: run questions.json once, frozen settings")
    p_ev.add_argument("--providers", nargs="+", default=["extractive", "ollama"])
    p_ev.add_argument("--force", action="store_true",
                      help="run again although results exist (reproduction only)")
    p_ev.set_defaults(func=cmd_evaluate)

    p_ask = sub.add_parser("ask", help="Answer a question with citations, or abstain")
    p_ask.add_argument("question")
    p_ask.add_argument("--extractive", action="store_true",
                       help="use the deterministic generator even if an API key is set")
    p_ask.add_argument("--provider", help="override LLM_PROVIDER from .env, e.g. ollama")
    p_ask.set_defaults(func=cmd_ask)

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
