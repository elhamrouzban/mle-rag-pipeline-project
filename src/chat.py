"""Chat service behind the web UI (app.py).

Loads the models once and answers one question at a time through the same
pipeline as ``ask`` and ``evaluate``; the UI adds no logic of its own, so what
users see is what was evaluated.

The stored index is opened per question and closed afterwards: SQLite
connections cannot be shared across the web server's threads, and local
Qdrant allows only one open client per folder. A lock keeps questions in
order. Each question is answered on its own (no chat memory), exactly like
the evaluated pipeline.
"""

import threading
import time
from dataclasses import dataclass

from .config import DEFAULT_MODEL_KEY, EMBEDDING_MODELS, PARENT_DB_PATH, QDRANT_PATH, RERANK
from .generation import Answer, ExtractiveGenerator, Generator
from .indexing import open_index
from .llm import PROVIDERS, llm_from_env
from .pipeline import answer

EXTRACTIVE = "extractive"


@dataclass(frozen=True)
class ChatReply:
    answer: Answer
    seconds: float


class ChatService:
    def __init__(self, embedder=None, reranker=None, open_retriever=None) -> None:
        """Arguments are for tests; by default the frozen production models load."""

        if embedder is None:
            from .embeddings import SentenceTransformerEmbedder

            embedder = SentenceTransformerEmbedder(
                EMBEDDING_MODELS[DEFAULT_MODEL_KEY], local_files_only=True
            )
        if reranker is None and RERANK:
            from .reranker import CrossEncoderReranker

            reranker = CrossEncoderReranker()
        self.embedder = embedder
        self.reranker = reranker
        self.extractive = ExtractiveGenerator(embedder)
        self._open = open_retriever or (lambda: open_index(embedder, QDRANT_PATH, PARENT_DB_PATH))
        self._generators: dict[str, Generator] = {EXTRACTIVE: self.extractive}
        self._lock = threading.Lock()

    def providers(self) -> list[str]:
        """Generators usable now: extractive, plus each LLM provider configured in .env."""

        names = [EXTRACTIVE]
        for name in PROVIDERS:
            if self.generator(name) is not None:
                names.append(name)
        return names

    def generator(self, name: str) -> Generator | None:
        if name not in self._generators:
            llm = llm_from_env(name)
            if llm is None:  # hosted provider without API key
                return None
            self._generators[name] = llm
        return self._generators[name]

    def ask(self, question: str, provider: str = EXTRACTIVE) -> ChatReply:
        generator = self.generator(provider) or self.extractive
        with self._lock:
            start = time.perf_counter()
            retriever = self._open()
            try:
                result = answer(question, retriever, generator,
                                reranker=self.reranker, fallback=self.extractive)
            finally:
                retriever.index.close()
                retriever.parents.close()
            return ChatReply(result, time.perf_counter() - start)
