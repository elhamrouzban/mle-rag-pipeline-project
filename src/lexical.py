"""Keyword (BM25) vectors for Qdrant's sparse index.

BM25 is a scoring formula, not a trained model. A chunk scores high for a
question when it contains the question's words, and more so when:

* the word is rare in the corpus (IDF): "429" counts more than "account";
* the word repeats in the chunk (TF), with diminishing returns (k1);
* the chunk is not longer than average (b normalises for length).

Qdrant computes IDF itself (``Modifier.IDF``) from the stored vectors. We
store the TF part per chunk; a question is a plain bag of its words.
"""

import re
import zlib
from collections import Counter

from qdrant_client import models

BM25_K1 = 1.2  # common default: how quickly repeated words stop adding score
BM25_B = 0.75  # common default: how strongly long chunks are penalised

# Small English list; words this common carry no meaning for matching.
STOPWORDS = frozenset(
    """a an and are as at be but by can do does for from has have how i if in
    is it its me my of on or our so than that the their them then there these
    they this to was we what when where which who why will with you your""".split()
)

TOKEN = re.compile(r"[a-z0-9]+")


def tokenize(text: str) -> list[str]:
    """Lowercase words and numbers, without stopwords. Keeps codes like '429'."""

    return [t for t in TOKEN.findall(text.lower()) if t not in STOPWORDS]


def term_id(token: str) -> int:
    """Stable integer ID for a word (sparse vectors are indexed by integers)."""

    return zlib.crc32(token.encode("utf-8"))


def _sparse(weights: dict[int, float]) -> models.SparseVector:
    ids = sorted(weights)
    return models.SparseVector(indices=ids, values=[weights[i] for i in ids])


def document_vectors(texts: list[str]) -> list[models.SparseVector]:
    """BM25 term weights (TF with saturation and length normalisation) per text."""

    token_lists = [tokenize(t) for t in texts]
    avg_len = sum(map(len, token_lists)) / max(len(token_lists), 1) or 1.0
    vectors = []
    for tokens in token_lists:
        norm = BM25_K1 * (1 - BM25_B + BM25_B * len(tokens) / avg_len)
        weights: dict[int, float] = {}
        for token, tf in Counter(tokens).items():
            weights[term_id(token)] = tf * (BM25_K1 + 1) / (tf + norm)
        vectors.append(_sparse(weights))
    return vectors


def query_vector(text: str) -> models.SparseVector | None:
    """One weight per distinct question word; ``None`` if nothing is left to match."""

    tokens = set(tokenize(text))
    return _sparse({term_id(t): 1.0 for t in tokens}) if tokens else None
