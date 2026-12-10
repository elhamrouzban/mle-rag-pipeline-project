"""Project settings and the embedding models we evaluate.

Every value a reviewer may need to reproduce a run lives here: paths, chunk
size, and each model's exact revision (the Git commit on Hugging Face).
"""

from dataclasses import dataclass
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
KNOWLEDGE_BASE_DIR = PROJECT_ROOT / "data" / "knowledge_base"
EVALUATION_DIR = PROJECT_ROOT / "data" / "evaluation"
STORAGE_DIR = PROJECT_ROOT / "storage"
QDRANT_PATH = STORAGE_DIR / "qdrant"
PARENT_DB_PATH = STORAGE_DIR / "parents.sqlite"

# Chunk size is chosen from the content, then checked against the model limit.
# 200 tokens fits every candidate model (MiniLM 256, MPNet 384, E5 512).
CHUNK_MAX_TOKENS = 200
TOP_K = 3

# Search: "dense" (meaning), "lexical" (BM25 keywords) or "hybrid" (both,
# fused with Reciprocal Rank Fusion). Hybrid fetches this many candidates
# from each search before fusing.
SEARCH_MODES = ("dense", "lexical", "hybrid")
SEARCH_MODE = "hybrid"
HYBRID_CANDIDATES = 10

# Re-ranking (pipeline step 4): fetch RERANK_CANDIDATES children, remove
# flagged ones, let the cross-encoder score each (question, chunk) pair,
# keep the best TOP_K.
RERANK = True
RERANK_CANDIDATES = 10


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
