"""Configuration loaded from environment variables for local or live runs."""

from dataclasses import dataclass
import os
from pathlib import Path

from dotenv import load_dotenv


@dataclass(frozen=True)
class ProviderConfig:
    """OpenAI-compatible generation provider details."""

    name: str
    api_key: str
    base_url: str
    model: str


@dataclass(frozen=True)
class Settings:
    """All configurable inputs for building and evaluating the pipeline."""

    data_dir: Path
    evaluation_file: Path
    storage_path: Path | None
    embedding_model: str
    top_k: int
    min_score: float
    provider: ProviderConfig

    @classmethod
    def from_env(cls, project_root: Path | None = None) -> "Settings":
        """Load local defaults while allowing explicit environment overrides."""

        load_dotenv()
        root = project_root or Path(__file__).resolve().parents[2]
        provider_name = os.getenv("LLM_PROVIDER", "groq").lower()
        providers = {
            "groq": ProviderConfig(
                "groq",
                os.getenv("GROQ_API_KEY", ""),
                "https://api.groq.com/openai/v1",
                os.getenv("GROQ_MODEL", "llama-3.1-8b-instant"),
            ),
            "mistral": ProviderConfig(
                "mistral",
                os.getenv("MISTRAL_API_KEY", ""),
                "https://api.mistral.ai/v1",
                os.getenv("MISTRAL_MODEL", "mistral-small-latest"),
            ),
        }
        provider = providers.get(provider_name, providers["groq"])
        storage_value = os.getenv("VECTOR_STORAGE_PATH", "")
        storage_path = Path(storage_value) if storage_value else None
        return cls(
            data_dir=root / "data" / "knowledge_base",
            evaluation_file=root / "data" / "evaluation" / "questions.json",
            storage_path=storage_path,
            embedding_model=os.getenv(
                "EMBEDDING_MODEL", "sentence-transformers/all-MiniLM-L6-v2"
            ),
            top_k=int(os.getenv("TOP_K", "3")),
            min_score=float(os.getenv("MIN_SCORE", "0.30")),
            provider=provider,
        )
