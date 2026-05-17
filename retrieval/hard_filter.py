"""
retrieval/hard_filter.py — Deterministic pre-filter before semantic search.

All filter functions are pure: same input → same output, no side effects.
Each filter only activates when its criterion is explicitly set (non-empty /
non-None / non-False), so an empty FilterCriteria is a no-op that returns
the full catalog unchanged.

Safety rule: apply_filters() NEVER returns an empty list.
If the combined filters would eliminate everything, it falls back to the full
unfiltered list with a WARNING. The retriever must always have candidates.
"""

import structlog
from pydantic import BaseModel

from catalog.schema import CatalogItem

logger = structlog.get_logger(__name__)


# ---------------------------------------------------------------------------
# Filter criteria model
# ---------------------------------------------------------------------------


class FilterCriteria(BaseModel):
    """Declarative specification of hard filters to apply before semantic search."""

    job_levels: list[str] = []
    """If non-empty, item must have at least one matching job level."""

    required_languages: list[str] = []
    """If non-empty, item must support at least one of these languages
    (substring match so 'Spanish' matches 'Latin American Spanish')."""

    test_type_codes: list[str] = []
    """If non-empty, item must have at least one matching type code letter."""

    max_duration_minutes: int | None = None
    """If set, item.duration_minutes must be <= this value.
    Items with None duration (variable / untimed) are kept."""

    remote_only: bool = False
    """If True, only include items where remote_testing is True."""

    def has_any_filter(self) -> bool:
        """Return True if at least one filter is active."""
        return bool(
            self.job_levels
            or self.required_languages
            or self.test_type_codes
            or self.max_duration_minutes is not None
            or self.remote_only
        )


# ---------------------------------------------------------------------------
# Individual filter predicates (pure functions)
# ---------------------------------------------------------------------------


def _matches_job_level(item: CatalogItem, levels: list[str]) -> bool:
    """True if item supports any of the requested job levels (case-insensitive)."""
    item_lower = {lvl.lower() for lvl in item.job_levels}
    return any(req.lower() in item_lower for req in levels)


def _matches_language(item: CatalogItem, languages: list[str]) -> bool:
    """True if item supports any of the requested languages.

    Uses substring match so 'Spanish' matches 'Latin American Spanish'.
    """
    item_langs_lower = [lang.lower() for lang in item.languages]
    for req in languages:
        req_lower = req.lower()
        if any(req_lower in item_lang for item_lang in item_langs_lower):
            return True
    return False


def _matches_type_code(item: CatalogItem, codes: list[str]) -> bool:
    """True if item has at least one of the requested type codes."""
    item_codes = set(item.test_type_codes)
    return bool(item_codes.intersection(codes))


def _matches_duration(item: CatalogItem, max_minutes: int) -> bool:
    """True if item duration is within the budget.

    Items with None duration (variable/untimed) pass the filter — they are
    kept so the user sees them and can make their own judgement.
    """
    if item.duration_minutes is None:
        return True
    return item.duration_minutes <= max_minutes


def _matches_remote(item: CatalogItem) -> bool:
    """True if item supports remote testing."""
    return item.remote_testing is True


# ---------------------------------------------------------------------------
# Public apply function
# ---------------------------------------------------------------------------


def apply_filters(items: list[CatalogItem], criteria: FilterCriteria) -> list[CatalogItem]:
    """Apply all active filters to the item list and return the filtered subset.

    Filters are applied sequentially.  Each filter only activates if its
    corresponding criterion field is non-empty / non-None / non-False.

    Args:
        items:    Full or previously filtered catalog list.
        criteria: FilterCriteria specifying which filters are active.

    Returns:
        Filtered list.  Falls back to the full `items` list if all filters
        together would produce an empty result (logged at WARNING).
    """
    if not criteria.has_any_filter():
        logger.debug("No active filters — returning all items", count=len(items))
        return items

    result = list(items)
    original_count = len(result)

    # --- Job level ---
    if criteria.job_levels:
        result = [i for i in result if _matches_job_level(i, criteria.job_levels)]
        logger.debug(
            "After job_level filter",
            remaining=len(result),
            filter=criteria.job_levels,
        )

    # --- Language ---
    if criteria.required_languages:
        result = [i for i in result if _matches_language(i, criteria.required_languages)]
        logger.debug(
            "After language filter",
            remaining=len(result),
            filter=criteria.required_languages,
        )

    # --- Test type codes ---
    if criteria.test_type_codes:
        result = [i for i in result if _matches_type_code(i, criteria.test_type_codes)]
        logger.debug(
            "After type_code filter",
            remaining=len(result),
            filter=criteria.test_type_codes,
        )

    # --- Max duration ---
    if criteria.max_duration_minutes is not None:
        result = [i for i in result if _matches_duration(i, criteria.max_duration_minutes)]
        logger.debug(
            "After duration filter",
            remaining=len(result),
            max_minutes=criteria.max_duration_minutes,
        )

    # --- Remote only ---
    if criteria.remote_only:
        result = [i for i in result if _matches_remote(i)]
        logger.debug("After remote_only filter", remaining=len(result))

    # Safety: never return empty
    if not result:
        logger.warning(
            "All filters produced empty result — falling back to full item list",
            original_count=original_count,
            criteria=criteria.model_dump(),
        )
        return list(items)

    logger.debug(
        "Filtering complete",
        before=original_count,
        after=len(result),
    )
    return result
