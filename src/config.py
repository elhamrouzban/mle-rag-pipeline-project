"""Project settings and the embedding models we evaluate.

Every value a reviewer may need to reproduce a run lives here: paths, chunk
size, and each model's exact revision (the Git commit on Hugging Face).
"""

from dataclasses import dataclass
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
KNOWLEDGE_BASE_DIR = PROJECT_ROOT / "data" / "knowledge_base"
EVALUATION_DIR = PROJECT_ROOT / "data" / "evaluation"
PROBES_PATH = PROJECT_ROOT / "data" / "probes" / "probes.json"  # own questions, diagnosis only
STORAGE_DIR = PROJECT_ROOT / "storage"
QDRANT_PATH = STORAGE_DIR / "qdrant"
PARENT_DB_PATH = STORAGE_DIR / "parents.sqlite"

# FROZEN 2026-12-10 (Phase 4) from calibration.json only, before questions.json
# was ever run: TOP_K, search mode and weights, re-ranker, evidence thresholds,
# extractive sentences, LLM provider/model/temperature/seed. Evidence:
# reports/calibration.md (`uv run python -m src calibrate`). Do not re-tune
# these on questions.json.

# Chunk size is chosen from the content, then checked against the model limit.
# 200 tokens fits every candidate model (MiniLM 256, MPNet 384, E5 512).
CHUNK_MAX_TOKENS = 200
# recall@k and MRR are 1.0 at k = 1, 3 and 5 on calibration, so k is set by
# principle: 3 leaves room for a second relevant document; 5 adds noise and
# narrows the re-rank gap (strongest must-abstain 0.000 -> 0.020).
TOP_K = 3

# Search: "dense" (meaning), "lexical" (BM25 keywords) or "hybrid" (both,
# fused with Reciprocal Rank Fusion). Hybrid fetches this many candidates
# from each search before fusing.
SEARCH_MODES = ("dense", "lexical", "hybrid")
SEARCH_MODE = "hybrid"
HYBRID_CANDIDATES = 10
# Weighted RRF: (dense, BM25). BM25 is for exact codes and numbers, not for
# general words, so it counts half as much as semantic search. Fixed by
# principle (not tuned), after BM25 promoted a chunk on the common word "days".
HYBRID_WEIGHTS = (1.0, 0.5)

# Re-ranking (pipeline step 4): fetch RERANK_CANDIDATES children, remove
# flagged ones, let the cross-encoder score each (question, chunk) pair,
# keep the best TOP_K.
RERANK = True
RERANK_CANDIDATES = 10
# If no candidate gets a re-rank score >= this, the re-ranker has no opinion
# (0.5 = sigmoid of logit 0: "as likely relevant as not") and its near-zero
# scores would reorder at random; keep the cosine order instead.
RERANK_NO_OPINION = 0.5

# Evidence threshold (pipeline step 5): abstain when BOTH the best cosine and
# the best re-rank score are below these values. Set by `calibrate-evidence`
# on calibration.json only (midpoint rule) and frozen before questions.json.
# Frozen 2026-12-10 from calibration (weakest answerable / strongest abstain),
# re-derived after weighted RRF + re-ranker fallback (questions.json not run):
# cosine 0.495 / 0.427 -> 0.461; re-rank 0.924 / 0.000 -> 0.462.
# (First freeze, before those changes: 0.442 / 0.472.)
EVIDENCE_MIN_COSINE = 0.461
EVIDENCE_MIN_RERANK = 0.462


@dataclass(frozen=True)
class RerankerSpec:
    name: str
    revision: str


RERANKER = RerankerSpec(
    name="cross-encoder/ms-marco-MiniLM-L6-v2",  # ~91 MB weights, trained on MS MARCO search pairs
    revision="233902d25c440f23af6f7d6e94d2946bac0bee0a",
)


@dataclass(frozen=True)
class EmbeddingModelSpec:
    """One embedding model, pinned to an exact revision for reproducibility."""

    name: str
    revision: str
    # Some models (E5) were trained with role prefixes and expect them.
    query_prefix: str = ""
    passage_prefix: str = ""


EMBEDDING_MODELS: dict[str, EmbeddingModelSpec] = {
    "minilm": EmbeddingModelSpec(
        name="sentence-transformers/all-MiniLM-L6-v2",
        revision="1110a243fdf4706b3f48f1d95db1a4f5529b4d41",
    ),
    "mpnet": EmbeddingModelSpec(
        name="sentence-transformers/all-mpnet-base-v2",
        revision="e8c3b32edf5434bc2275fc9bab85f82640a19130",
    ),
    "e5": EmbeddingModelSpec(
        name="intfloat/multilingual-e5-small",
        revision="614241f622f53c4eeff9890bdc4f31cfecc418b3",
        query_prefix="query: ",
        passage_prefix="passage: ",
    ),
}
# Selected after comparing all three on calibration.json (WORKFLOW.md, Phase 2):
# best MRR@3 (1.000) and largest score gap between answerable and
# must-abstain questions (+0.068).
DEFAULT_MODEL_KEY = "mpnet"
