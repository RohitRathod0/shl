"""
catalog/schema.py — Canonical internal representation of a single SHL assessment.

CatalogItem is the single source of truth that flows through the entire system:
  loader → preprocessor → FAISS index → retriever → API response

Design choices:
  - frozen=True   → items are immutable once created (safe to use as dict keys)
  - extra='forbid' → no surprise fields slip through from the raw catalog
  - embed_text     → computed ONCE at preprocessing, stored on the item
                      so embedding is always deterministic and reproducible
"""

from pydantic import ConfigDict, field_validator
from pydantic import BaseModel


class CatalogItem(BaseModel):
    """Validated, canonical representation of one SHL assessment product."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    # ------------------------------------------------------------------
    # Identity
    # ------------------------------------------------------------------
    entity_id: str
    """Unique identifier taken directly from the raw catalog JSON."""

    name: str
    """Human-readable display name of the assessment."""

    url: str
    """Canonical SHL catalog URL — this goes into every recommendation."""

    # ------------------------------------------------------------------
    # Descriptive content
    # ------------------------------------------------------------------
    description: str
    """Full description text. Empty string if absent — never None."""

    # ------------------------------------------------------------------
    # Classification
    # ------------------------------------------------------------------
    test_type_keys: list[str]
    """Full category names e.g. ['Knowledge & Skills', 'Simulations']."""

    test_type_codes: list[str]
    """Letter codes derived from test_type_keys e.g. ['K', 'S']."""

    job_levels: list[str]
    """Applicable job levels e.g. ['Entry-Level', 'Graduate']."""

    languages: list[str]
    """Supported language strings."""

    # ------------------------------------------------------------------
    # Timing
    # ------------------------------------------------------------------
    duration_minutes: int | None
    """Parsed integer duration. None when variable / untimed / unparseable."""

    duration_raw: str
    """Original duration string from the catalog, for display purposes."""

    # ------------------------------------------------------------------
    # Capability flags
    # ------------------------------------------------------------------
    remote_testing: bool
    """True when remote proctoring / delivery is supported."""

    adaptive_irt: bool
    """True when the assessment uses adaptive / IRT scoring."""

    # ------------------------------------------------------------------
    # Embedding
    # ------------------------------------------------------------------
    embed_text: str
    """Pre-computed string fed to the sentence transformer.
    Created once by the preprocessor; never recomputed at query time."""

    # ------------------------------------------------------------------
    # Validators
    # ------------------------------------------------------------------

    @field_validator("url")
    @classmethod
    def url_must_be_shl(cls, v: str) -> str:
        """Ensure every item has a valid SHL catalog URL."""
        if not v.startswith("https://www.shl.com/"):
            raise ValueError(
                f"url must start with 'https://www.shl.com/', got: {v!r}"
            )
        return v

    @field_validator("name", "entity_id")
    @classmethod
    def must_not_be_empty(cls, v: str) -> str:
        """Ensure identity fields are non-blank."""
        if not v.strip():
            raise ValueError("Field must not be empty or whitespace-only.")
        return v
