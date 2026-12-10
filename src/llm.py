"""Optional LLM provider from .env (assignment rule 7: secrets only in .env).

Hosted providers need an API key; without it ``llm_from_env`` returns None
and the pipeline uses the deterministic extractive generator. ``ollama``
runs a local model (no key, no data leaves the computer) through Ollama's
OpenAI-compatible endpoint.
"""

import os
from dataclasses import dataclass, field

from dotenv import load_dotenv

from .config import PROJECT_ROOT
from .generation import LLMGenerator


@dataclass(frozen=True)
class Provider:
    key_env: str | None  # None: local provider, no key needed
    model_env: str
    default_model: str
    langchain_provider: str
    base_url: str | None = None
    timeout: int = 30
    extra: dict = field(default_factory=dict)


PROVIDERS = {
    "groq": Provider("GROQ_API_KEY", "GROQ_MODEL", "openai/gpt-oss-20b", "groq"),
    "mistral": Provider("MISTRAL_API_KEY", "MISTRAL_MODEL", "ministral-14b-latest", "mistralai"),
    "openai": Provider("OPENAI_API_KEY", "OPENAI_MODEL", "gpt-6-luna", "openai"),
    "google": Provider("GOOGLE_API_KEY", "GOOGLE_MODEL", "gemma-4-26b-a4b-it", "google_genai"),
    # OpenRouter speaks the OpenAI protocol.
    "openrouter": Provider("OPENROUTER_API_KEY", "OPENROUTER_MODEL",
                           "google/gemma-4-26b-a4b-it:free", "openai",
                           "https://openrouter.ai/api/v1"),
    # Local model via Ollama (OpenAI-compatible API). Qwen3.5 "thinks" before
    # answering (about 1,350 hidden tokens, ~2 min on this laptop);
    # reasoning_effort "none" turns that off (~50 tokens, ~8 s, same answer).
    # seed + temperature 0 (set below) make repeated runs give the same text.
    "ollama": Provider(None, "OLLAMA_MODEL", "qwen3.5:9b", "openai",
                       "http://localhost:11434/v1", timeout=120,
                       extra={"reasoning_effort": "none", "seed": 0}),
}


def llm_from_env(name: str | None = None) -> LLMGenerator | None:
    """Build the configured chat model, or None when its API key is missing.

    ``name`` overrides ``LLM_PROVIDER`` from .env (e.g. ``ask --provider ollama``).
    """

    load_dotenv(PROJECT_ROOT / ".env")
    name = (name or os.getenv("LLM_PROVIDER", "groq")).strip().lower()
    provider = PROVIDERS.get(name)
    if provider is None:
        raise ValueError(f"Unknown LLM_PROVIDER {name!r}; use one of {sorted(PROVIDERS)}")
    if provider.key_env is None:
        api_key = "local"  # the client requires a value; Ollama ignores it
    else:
        api_key = os.getenv(provider.key_env, "").strip()
        if not api_key:
            return None
    model = os.getenv(provider.model_env, "").strip() or provider.default_model

    from langchain.chat_models import init_chat_model  # heavy import, only when used

    options = {"base_url": provider.base_url} if provider.base_url else {}
    client = init_chat_model(
        model=model, model_provider=provider.langchain_provider, api_key=api_key,
        temperature=0, max_tokens=512, timeout=provider.timeout, max_retries=1,
        **options, **provider.extra,
    )
    return LLMGenerator(client, mode=f"llm {name}/{model}")
