"""
app/config.py — Single source of truth for all configuration.

Uses pydantic-settings so all values are read from environment variables
or the .env file automatically. Every other module imports `get_settings()`
from here — nobody reads os.environ directly.

Phase 2 additions: Gemini LLM configuration fields.

The @lru_cache(maxsize=1) on get_settings() ensures the Settings object is
created exactly once per process. In tests you can override this via
FastAPI's dependency-injection override or by calling get_settings.cache_clear().
"""

from functools import lru_cache

from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    """Application-wide settings, loaded from environment / .env file."""

    # ------------------------------------------------------------------
    # Data paths
    # ------------------------------------------------------------------
    catalog_path: str = "data/shl_product_catalog.json"
    faiss_index_path: str = "data/faiss.index"
    embeddings_path: str = "data/embeddings_meta.json"

    # ------------------------------------------------------------------
    # Model settings
    # ------------------------------------------------------------------
    embedding_model: str = "all-MiniLM-L6-v2"
    top_k_semantic: int = 20

    # ------------------------------------------------------------------
    # Phase 2 — LLM / Gemini configuration
    # ------------------------------------------------------------------
    gemini_api_key: str = ""
    """Google AI Studio API key. Required for Phase 2. Get from aistudio.google.com."""

    gemini_model: str = "gemini-1.5-flash"
    """Gemini model identifier. Default is Flash for speed and cost efficiency."""

    llm_temperature: float = 0.0
    """Zero for deterministic, reproducible recommendations."""

    llm_max_tokens: int = 2048
    """Max output tokens per LLM call. 2048 covers 10 recommendations + reply text."""

    llm_timeout_seconds: int = 25
    """Hard timeout for LLM calls. 25s leaves 5s buffer inside a 30s evaluator limit."""

    # ------------------------------------------------------------------
    # Observability & runtime
    # ------------------------------------------------------------------
    log_level: str = "INFO"
    env: str = "development"

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        # Allow extra env vars without raising an error
        extra="ignore",
    )


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    """Return the cached Settings singleton.

    Call `get_settings.cache_clear()` in tests to force re-creation.
    """
    return Settings()
