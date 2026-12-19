from functools import lru_cache
from pathlib import Path
from typing import Literal

from pydantic import Field, SecretStr
from pydantic_settings import BaseSettings, SettingsConfigDict

PROJECT_ROOT = Path(__file__).resolve().parents[3]


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_file=PROJECT_ROOT / ".env",
        env_file_encoding="utf-8",
        extra="ignore",
        case_sensitive=False,
    )

    app_name: str = "Production RAG"
    environment: Literal["development", "test", "production"] = "development"
    database_url: str = "postgresql+asyncpg://rag:change-me-local-only@localhost:5432/rag"
    qdrant_url: str = "http://localhost:6333"
    qdrant_api_key: SecretStr | None = None
    redis_url: str = "redis://localhost:6379/0"
    gcs_bucket: str = ""
    gcs_seed_prefix: str = "seed/"
    max_upload_bytes: int = 25 * 1024 * 1024
    session_retention_days: int = 7
    qdrant_collection: str = "rag_chunks"
    qdrant_dense_vector_size: int = 1024
    cors_origins: list[str] = [
        "http://localhost:5173",
        "http://127.0.0.1:5173",
        "http://localhost:4173",
    ]
    voyage_embedding_model: str = "voyage-3"
    voyage_api_url: str = "https://api.voyageai.com/v1/embeddings"
    voyage_embedding_batch_size: int = Field(default=32, ge=1, le=1000)
    voyage_embedding_batch_delay_seconds: float = Field(default=0.0, ge=0.0, le=300.0)
    voyage_embedding_rate_limit_retries: int = Field(default=5, ge=0, le=10)
    voyage_rerank_model: str = "rerank-2"
    voyage_rerank_api_url: str = "https://api.voyageai.com/v1/rerank"
    rerank_threshold: float = Field(default=0.35, ge=0.0, le=1.0)
    unstructured_api_url: str | None = None
    unstructured_api_key: SecretStr | None = None
    voyage_api_key: SecretStr | None = None
    llm_provider: Literal["groq"] = "groq"
    llm_api_key: SecretStr | None = None
    llm_model: str = "openai/gpt-oss-120b"
    llm_api_base_url: str = "https://api.groq.com/openai/v1"
    langfuse_public_key: SecretStr | None = None
    langfuse_secret_key: SecretStr | None = None
    langfuse_host: str | None = None


@lru_cache
def get_settings() -> Settings:
    return Settings()
