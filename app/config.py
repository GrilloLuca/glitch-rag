from functools import lru_cache
from pathlib import Path
from typing import Literal

from pydantic import Field, SecretStr, field_validator
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=".env", extra="ignore")

    app_name: str = "Glitch RAG"
    app_description: str = (
        "Glitch!, un'app Android per applicare effetti glitch a foto e video"
    )
    llm_base_url: str = "http://localhost:11434/v1"
    llm_model: str = "qwen2.5:1.5b"
    llm_api_key: SecretStr
    llm_timeout_seconds: float = Field(default=30.0, gt=0)
    log_level: Literal["DEBUG", "INFO", "WARNING", "ERROR"] = "INFO"
    embedding_model: str = "bge-m3"
    # Embeddings may come from another provider than chat (e.g. Gemini chat, bge-m3 on
    # Ollama). When unset they use the chat endpoint and key.
    embedding_base_url: str | None = None
    embedding_api_key: SecretStr | None = None
    # Output size for models that support it (e.g. 1536 for gemini-embedding-2).
    embedding_dimensions: int | None = Field(default=None, gt=0)
    # Asymmetric models want different text for queries and documents, e.g. for
    # gemini-embedding-2: "task: search result | query: {text}" and
    # "title: {title} | text: {text}". The defaults reproduce the bge-m3 indexes.
    embedding_query_template: str = "{text}"
    embedding_document_template: str | None = None
    embedding_batch_size: int = Field(default=32, gt=0)
    index_dir: Path = Path("data/index")
    docs_index_dir: Path = Path("data/index_docs")
    effects_file: Path = Path("config/effects.toml")
    effect_mentions_file: Path = Path("data/effect_mentions.jsonl")
    search_backend: Literal["numpy", "qdrant"] = "numpy"
    qdrant_url: str = "http://localhost:6333"
    qdrant_exact: bool = False
    llm_reasoning_effort: str | None = None
    # Public deployment: endpoints other than /ask are turned off and /ask is rate limited.
    public_mode: bool = False
    ask_limit_per_minute: int = Field(default=5, gt=0)
    ask_limit_per_day: int = Field(default=50, gt=0)
    ask_limit_global_per_day: int = Field(default=500, gt=0)
    judge_model: str | None = None
    judge_reasoning_effort: str | None = None

    @field_validator(
        "embedding_base_url",
        "embedding_api_key",
        "embedding_dimensions",
        "embedding_document_template",
        "llm_reasoning_effort",
        mode="before",
    )
    @classmethod
    def empty_means_unset(cls, value):
        """EMBEDDING_BASE_URL= on the command line switches an option off, as if unset."""
        return None if value == "" else value


@lru_cache
def get_settings() -> Settings:
    return Settings()

def judge_settings(settings: Settings) -> Settings:
    if settings.judge_model is None:
        return settings
    return settings.model_copy(
        update={
            "llm_model": settings.judge_model,
            "llm_reasoning_effort": settings.judge_reasoning_effort,
        }
    )