"""
agent/llm.py — Singleton Gemini LLM client.

All nodes call get_llm() — never instantiate ChatGoogleGenerativeAI directly
in a node. This ensures:
  - The model is initialized once (HTTP pool, API key validation)
  - Configuration is always sourced from settings, not scattered in nodes
  - Tests can patch get_llm() in one place to mock all LLM calls

Why not with_structured_output?
  It adds an extra internal LLM call for schema coercion. Instead, every node
  uses JSON mode via prompt instructions and parses manually with json.loads().
  This is faster and gives explicit control over the raw string for debugging.
"""

from functools import lru_cache

import structlog
from langchain_google_genai import ChatGoogleGenerativeAI

from app.config import get_settings

logger = structlog.get_logger(__name__)


@lru_cache(maxsize=1)
def get_llm() -> ChatGoogleGenerativeAI:
    """Return the cached Gemini LLM singleton.

    Creates the client on first call; reuses it on all subsequent calls.
    Call get_llm.cache_clear() in tests to reset.
    """
    settings = get_settings()

    logger.info(
        "Initialising Gemini LLM client",
        model=settings.gemini_model,
        temperature=settings.llm_temperature,
        max_tokens=settings.llm_max_tokens,
    )

    return ChatGoogleGenerativeAI(
        model=settings.gemini_model,
        temperature=settings.llm_temperature,
        max_output_tokens=settings.llm_max_tokens,
        convert_system_message_to_human=True,  # Required for Gemini API
        google_api_key=settings.gemini_api_key,
    )
