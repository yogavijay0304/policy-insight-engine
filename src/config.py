"""Centralized configuration for the Policy Insight Engine."""

from pathlib import Path
from pydantic import Field, field_validator
from pydantic_settings import BaseSettings, SettingsConfigDict


PROJECT_ROOT = Path(__file__).resolve().parent.parent
_PLACEHOLDER_KEYS = {"", "your_gemini_api_key_here", "your-api-key", "changeme"}


class Settings(BaseSettings):
    """Application settings loaded from environment variables and `.env`."""

    model_config = SettingsConfigDict(
        env_file=PROJECT_ROOT / ".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )

    # Gemini API
    gemini_api_key: str = Field(default="", description="Google AI Studio API key.")

    @field_validator("gemini_api_key", mode="before")
    @classmethod
    def _clean_api_key(cls, value: object) -> str:
        if not isinstance(value, str):
            return ""
        cleaned = value.strip().strip('"').strip("'").strip()
        if cleaned.lower() in _PLACEHOLDER_KEYS:
            return ""
        return cleaned
    gemini_generation_model: str = Field(
        default="gemini-3.5-flash-lite",
        description="Free-tier eligible Gemini generation model ID.",
    )

    @field_validator("gemini_generation_model", mode="before")
    @classmethod
    def _upgrade_retired_model(cls, value: object) -> str:
        if not isinstance(value, str) or not value.strip():
            return "gemini-3.5-flash-lite"
        cleaned = value.strip()
        if cleaned in {"gemini-2.5-flash", "models/gemini-2.5-flash"}:
            return "gemini-3.5-flash-lite"
        return cleaned
    gemini_embedding_model: str = Field(
        default="gemini-embedding-001",
        description="Gemini embedding model ID.",
    )
    embedding_dimensions: int = Field(
        default=768,
        ge=128,
        le=3072,
        description="Matryoshka embedding output dimensionality.",
    )

    # Free-tier pacing & caching
    rpm_limit: int = Field(default=10, ge=1, description="Max requests per minute.")
    max_retries: int = Field(default=4, ge=0, description="Retry attempts on transient errors.")
    cache_db_path: Path = Field(
        default=PROJECT_ROOT / ".cache" / "policy_engine_cache.sqlite3",
        description="SQLite path for caching embeddings and extracted claims.",
    )

    # Paths & chunking
    policies_dir: Path = Field(default=PROJECT_ROOT / "data" / "policies")
    chunk_size_chars: int = Field(default=1200, ge=200)
    chunk_overlap_chars: int = Field(default=200, ge=0)
    top_k_per_doc: int = Field(default=2, ge=1)
    max_total_chunks: int = Field(default=12, ge=1)


settings = Settings()
