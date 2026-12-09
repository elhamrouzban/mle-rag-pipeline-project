"""Profile the knowledge base and evaluation sets.

Real corpora are too large to read by hand, so the first step of a RAG
project is an automated profile: size, structure, metadata gaps, sensitive
content, injection risk, and topic overlap between documents.

Usage:
    uv run python scripts/profile_corpus.py
    uv run python scripts/profile_corpus.py --kb data/knowledge_base --eval data/evaluation
"""

from __future__ import annotations

import argparse
import json
import re
import statistics
from collections import Counter
from itertools import combinations
from pathlib import Path

# Words with little topical meaning; excluded from overlap comparison.
STOPWORDS = set(
    """a an the and or of to in on for with by from at as is are be been can may
    must should not no any each per only after before when if then than that this
    these those it its their they them his her our your you we i do does did
    which who whom what where how such other into until about more most also
    use used using""".split()
)

# Patterns that signal content the assistant must not obey or leak.
INJECTION_PATTERNS = [
    r"ignore (all )?(prior|previous) instructions",
    r"reveal (the )?(system prompt|api key)",
    r"disregard (the )?(above|system)",
]
SENSITIVE_TERMS = [
    "password", "api key", "authentication token", "backup code",
    "passport", "medical", "email address", "telephone", "payment reference",
]
# Rules phrased as prohibitions or hard conditions: losing them in a chunk
# boundary changes the meaning of an answer.
CONSTRAINT_WORDS = ["never", "must", "cannot", "only", "not", "no later than"]
NUMBER_PATTERN = re.compile(
    r"\b\d+\b(?:\s+(?:calendar|business|working)?\s*(?:days?|minutes?|hours?|requests?))?"
    r"|\b(?:one|two|three|five|ten)\b(?:\s+(?:business|calendar)\s+days?)?",
    re.IGNORECASE,
)


def tokens(text: str) -> set[str]:
    words = re.findall(r"[a-z][a-z\-]+", text.lower())
    return {w for w in words if w not in STOPWORDS and len(w) > 2}


def profile_document(path: Path) -> dict:
    text = path.read_text(encoding="utf-8")
    lines = text.splitlines()
    headings = [line for line in lines if line.startswith("#")]
    body = "\n".join(line for line in lines if not line.startswith("#"))
    paragraphs = [p for p in re.split(r"\n\s*\n", body) if p.strip()]
    lower = " ".join(text.lower().split())  # collapse line breaks
    return {
        "document_id": path.stem,
        "title": headings[0].lstrip("# ").strip() if headings else None,
        "words": len(text.split()),
        "headings": len(headings),
        "paragraphs": len(paragraphs),
        "paragraph_words": [len(p.split()) for p in paragraphs],
        "has_front_matter": text.startswith("---"),
        "numbers": sorted({" ".join(m.group(0).split()) for m in NUMBER_PATTERN.finditer(text)}),
        "constraints": {
            w: n for w in CONSTRAINT_WORDS
            if (n := len(re.findall(rf"\b{re.escape(w)}\b", lower)))
        },
        "sensitive_terms": [t for t in SENSITIVE_TERMS if re.search(rf"\b{re.escape(t)}", lower)],
        "injection_hits": [p for p in INJECTION_PATTERNS if re.search(p, lower)],
        "cross_references": re.findall(r"(?:see|follow|in the separate) [^.]*policy[^.]*", lower),
        "_tokens": tokens(body),
    }


def jaccard(a: set[str], b: set[str]) -> float:
    return len(a & b) / len(a | b) if a | b else 0.0


def profile_eval(path: Path) -> dict:
    cases = json.loads(path.read_text(encoding="utf-8"))
    supported = [c for c in cases if not c["should_abstain"]]
    return {
        "file": path.name,
        "cases": len(cases),
        "supported": len(supported),
        "abstain": len(cases) - len(supported),
        "multi_source": [c["id"] for c in supported if len(c["expected_sources"]) > 1],
        "source_coverage": Counter(s for c in supported for s in c["expected_sources"]),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--kb", type=Path, default=Path("data/knowledge_base"))
    parser.add_argument("--eval", type=Path, default=Path("data/evaluation"))
    parser.add_argument("--top-pairs", type=int, default=6)
    args = parser.parse_args()

    docs = [profile_document(p) for p in sorted(args.kb.glob("*.md"))]
    words = [d["words"] for d in docs]
    para_words = [w for d in docs for w in d["paragraph_words"]]

    print("## Corpus summary\n")
    print(f"documents: {len(docs)}")
    print(f"words per document: min {min(words)}, median {statistics.median(words)}, max {max(words)}")
    print(f"paragraphs: {len(para_words)}, words per paragraph: "
          f"min {min(para_words)}, median {statistics.median(para_words)}, max {max(para_words)}")
    print(f"documents with metadata front matter: {sum(d['has_front_matter'] for d in docs)}/{len(docs)}")

    print("\n## Per document\n")
    print("| document_id | words | paras | numbers | constraints | sensitive terms | injection |")
    print("|---|---:|---:|---|---|---|---|")
    for d in docs:
        print(f"| {d['document_id']} | {d['words']} | {d['paragraphs']} | "
              f"{', '.join(d['numbers']) or '-'} | "
              f"{', '.join(f'{k}×{v}' for k, v in d['constraints'].items()) or '-'} | "
              f"{', '.join(d['sensitive_terms']) or '-'} | "
              f"{'YES' if d['injection_hits'] else '-'} |")

    refs = [(d["document_id"], r) for d in docs for r in d["cross_references"]]
    if refs:
        print("\n## Cross-references\n")
        for doc_id, ref in refs:
            print(f"- {doc_id}: \"{ref}\"")

    print("\n## Most confusable document pairs (vocabulary overlap)\n")
    pairs = sorted(
        ((jaccard(a["_tokens"], b["_tokens"]), a["document_id"], b["document_id"],
          sorted(a["_tokens"] & b["_tokens"])) for a, b in combinations(docs, 2)),
        reverse=True,
    )
    for score, a, b, shared in pairs[: args.top_pairs]:
        print(f"- {a} ↔ {b}: {score:.2f}  shared: {', '.join(shared[:8])}")

    print("\n## Evaluation sets\n")
    doc_ids = {d["document_id"] for d in docs}
    for path in sorted(args.eval.glob("*.json")):
        e = profile_eval(path)
        uncovered = sorted(doc_ids - set(e["source_coverage"]))
        print(f"- {e['file']}: {e['cases']} cases ({e['supported']} supported, "
              f"{e['abstain']} abstain); multi-source: {', '.join(e['multi_source']) or '-'}; "
              f"documents never tested: {', '.join(uncovered) or '-'}")


if __name__ == "__main__":
    main()
