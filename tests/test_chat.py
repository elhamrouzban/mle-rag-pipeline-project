import sqlite3

import pytest

import src.chat as chat_module
from src.chat import EXTRACTIVE, ChatService
from src.indexing import build_index


def make_service(fake_embedder, fake_reranker, opened):
    def open_retriever():
        retriever = build_index(fake_embedder).retriever
        opened.append(retriever)
        return retriever

    return ChatService(fake_embedder, fake_reranker, open_retriever)


def test_question_runs_the_pipeline_and_closes_the_index(fake_embedder, fake_reranker):
    opened = []
    chat = make_service(fake_embedder, fake_reranker, opened)
    reply = chat.ask("How long does a refund take after a duplicate charge?", EXTRACTIVE)
    assert reply.answer.status in {"answered", "abstained"}
    assert reply.seconds >= 0
    assert len(opened) == 1
    with pytest.raises(sqlite3.ProgrammingError):  # closed after the answer
        opened[0].parents.get_many(["x"])


def test_guard_reply_needs_no_generator(fake_embedder, fake_reranker):
    chat = make_service(fake_embedder, fake_reranker, [])
    reply = chat.ask("hi", EXTRACTIVE)
    assert reply.answer.status == "guard"
    assert reply.answer.text


def test_providers_list_only_usable_generators(fake_embedder, fake_reranker, monkeypatch):
    monkeypatch.setattr(chat_module, "llm_from_env", lambda name: None)  # no keys, no Ollama
    chat = make_service(fake_embedder, fake_reranker, [])
    assert chat.providers() == [EXTRACTIVE]
    # an unusable provider falls back to the extractive generator
    assert chat.ask("How do I reset my password?", "groq").answer.mode in {"extractive", ""}
