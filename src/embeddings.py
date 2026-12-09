"""Local embedding models loaded through the Sentence Transformers library.

The model weights live in the Hugging Face cache (~/.cache/huggingface), not
in this repository. A pinned revision guarantees the same model every run.
"""

from typing import Protocol

import numpy as np

from .config import EmbeddingModelSpec


class Embedder(Protocol):
    """What the index needs from any embedding model (real or test fake)."""

    name: str

    @property
    def dimension(self) -> int: ...

    def count_tokens(self, text: str) -> int: ...

    def embed_passages(self, texts: list[str]) -> np.ndarray: ...

    def embed_query(self, text: str) -> np.ndarray: ...


class SentenceTransformerEmbedder:
    """Runs a pinned Hugging Face model locally on CPU."""

    def __init__(self, spec: EmbeddingModelSpec, local_files_only: bool = False) -> None:
        # Imported here so tests with a fake embedder do not load torch.
        from sentence_transformers import SentenceTransformer

        self.spec = spec
        self.name = spec.name
        self._model = SentenceTransformer(
            spec.name,
            revision=spec.revision,
            device="cpu",
            local_files_only=local_files_only,
        )
        self.max_seq_length = int(self._model.max_seq_length)
        self._dimension = int(self._model.get_embedding_dimension())

    @property
    def dimension(self) -> int:
        return self._dimension

    def count_tokens(self, text: str) -> int:
        """Count with the model's own tokenizer, including special tokens."""

        return len(self._model.tokenizer(self.spec.passage_prefix + text)["input_ids"])

    def _encode(self, texts: list[str]) -> np.ndarray:
        vectors = self._model.encode(
            texts,
            normalize_embeddings=True,  # unit length -> cosine similarity
            convert_to_numpy=True,
            show_progress_bar=False,
        )
        return np.asarray(vectors, dtype=np.float32)

    def embed_passages(self, texts: list[str]) -> np.ndarray:
        return self._encode([self.spec.passage_prefix + t for t in texts])

    def embed_query(self, text: str) -> np.ndarray:
        return self._encode([self.spec.query_prefix + text])[0]
