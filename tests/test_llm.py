import pytest

from src.llm import PROVIDERS, llm_from_env


def test_no_api_key_means_no_llm(monkeypatch):
    monkeypatch.setenv("LLM_PROVIDER", "groq")
    monkeypatch.setenv("GROQ_API_KEY", "")  # set (empty) wins over .env
    assert llm_from_env() is None


def test_unknown_provider_is_rejected(monkeypatch):
    monkeypatch.setenv("LLM_PROVIDER", "acme")
    with pytest.raises(ValueError, match="Unknown LLM_PROVIDER"):
        llm_from_env()


def test_every_provider_in_env_example_is_supported():
    assert set(PROVIDERS) == {"groq", "mistral", "openai", "google", "openrouter", "ollama"}


def test_local_ollama_needs_no_key_and_disables_thinking(monkeypatch):
    monkeypatch.delenv("OLLAMA_MODEL", raising=False)
    llm = llm_from_env("ollama")  # builds the client only; no network call
    assert llm is not None and llm.mode == "llm ollama/qwen3.5:9b"
    assert PROVIDERS["ollama"].extra == {"reasoning_effort": "none", "seed": 0}
