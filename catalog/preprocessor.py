"""
catalog/preprocessor.py — Transform raw catalog dicts → validated CatalogItem objects.

All business logic about the catalog format lives here:
  - test_type letter-code mapping
  - duration string parsing
  - bool normalisation for yes/no fields
  - embed_text construction

The preprocessor is intentionally tolerant: one bad item produces a WARNING
and is skipped — it never crashes the application.
"""

import re
from typing import Any

import structlog
from pydantic import ValidationError

from catalog.schema import CatalogItem

logger = structlog.get_logger(__name__)

# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------

# Mapping from full category name → single letter code.
# Derived from the SHL assessment type taxonomy used in the assignment spec.
TEST_TYPE_CODE_MAP: dict[str, str] = {
    "Ability & Aptitude": "A",
    "Assessment Exercises": "E",
    "Biodata & Situational Judgment": "B",
    "Competencies": "C",
    "Development & 360": "D",
    "Knowledge & Skills": "K",
    "Personality & Behavior": "P",
    "Simulations": "S",
}

# Category-level keyword expansions used to narrow the vocabulary gap between
# recruiter phrasing ("leadership benchmark", "competency fit") and catalog
# phrasing ("questionnaire", "profile", "framework").
CATEGORY_KEYWORD_MAP: dict[str, str] = {
    "Ability & Aptitude": "reasoning aptitude problem solving numerical verbal inductive cognitive ability",
    "Assessment Exercises": "exercise inbox case study role play practical evaluation",
    "Biodata & Situational Judgment": "situational judgment scenario decision making behavioral fit",
    "Competencies": "competency framework benchmark interview profiling potential leadership fit",
    "Development & 360": "development feedback coaching growth 360 leadership development",
    "Knowledge & Skills": "technical knowledge domain expertise coding software skills test",
    "Personality & Behavior": "personality behavioural behavior work style questionnaire leadership potential selection fit",
    "Simulations": "simulation realistic job preview customer interaction hands on exercise",
}

# Regex to extract a leading integer from duration strings like:
#   "Approximate Completion Time in minutes = 30"
#   "30 minutes"
#   "30"
_DURATION_RE = re.compile(r"(\d+)\s*(?:minutes?)?", re.IGNORECASE)

_PACKAGED_DESCRIPTION_MARKERS = {
    "solution includes",
    "job-focused assessment",
    "precise fit",
    "virtual assessment and development center",
}


# ---------------------------------------------------------------------------
# Private helpers
# ---------------------------------------------------------------------------


def _parse_duration(raw: str) -> int | None:
    """Extract an integer minute count from a raw duration string.

    Returns None for empty, 'Untimed', 'Variable', or unrecognised strings.

    Examples:
        'Approximate Completion Time in minutes = 30' → 30
        '15 minutes'                                   → 15
        ''                                             → None
        'Untimed'                                      → None
    """
    if not raw:
        return None
    # Skip strings that clearly are not numeric durations
    lower = raw.lower().strip()
    if any(kw in lower for kw in ("untimed", "variable", "n/a", "varies")):
        return None

    match = _DURATION_RE.search(raw)
    if match:
        return int(match.group(1))
    return None


def _normalize_bool(val: Any) -> bool:  # noqa: ANN401
    """Convert 'yes'/'no' (or True/False) to a Python bool.

    Case-insensitive. Defaults to False for any unexpected value.
    """
    if isinstance(val, bool):
        return val
    if isinstance(val, str):
        return val.strip().lower() == "yes"
    return False


def _build_embed_text(name: str, description: str, keys: list[str], job_levels: list[str]) -> str:
    """Build the string that will be encoded into a vector.

    Format:
        '<name>. <description> Categories: <key1, key2>. Job levels: <lvl1, lvl2>. Suitable for: <expanded keywords>.'

    The 'Suitable for' section expands job level names into natural-language
    role signals so queries like 'CXO executive leadership hiring' retrieve
    senior-level assessments correctly despite vocabulary mismatch.
    """
    # Job-level → natural language keyword expansions
    _LEVEL_KEYWORDS: dict[str, str] = {
        "Executive": "executive CXO C-suite CEO CFO COO senior vice president VP head of function top-level leadership selection",
        "Director": "director senior director leadership selection top management hiring benchmark",
        "Manager": "manager people manager team lead management hiring leadership",
        "Front Line Manager": "front line manager team leader supervisor first-level management",
        "Supervisor": "supervisor team leader front line people management",
        "Professional Individual Contributor": "senior professional individual contributor specialist experienced hire technical role",
        "Mid-Professional": "mid-level professional experienced associate hire",
        "Graduate": "graduate entry-level new hire campus recruitment trainee recent graduate",
        "Entry-Level": "entry level junior new hire volume screening high volume",
        "General Population": "general population all levels broad screening workforce",
    }

    parts = [f"{name}."]
    if description:
        parts.append(description)
    if keys:
        parts.append(f"Categories: {', '.join(keys)}.")
        category_expansions = [CATEGORY_KEYWORD_MAP[key] for key in keys if key in CATEGORY_KEYWORD_MAP]
        if category_expansions:
            seen: set[str] = set()
            unique_words: list[str] = []
            for phrase in category_expansions:
                for word in phrase.split():
                    if word not in seen:
                        seen.add(word)
                        unique_words.append(word)
            parts.append(f"Assessment focus: {' '.join(unique_words)}.")
    if job_levels:
        parts.append(f"Job levels: {', '.join(job_levels)}.")
        # Add expanded keyword signal for the most senior levels present
        expansions = [_LEVEL_KEYWORDS[lvl] for lvl in job_levels if lvl in _LEVEL_KEYWORDS]
        if expansions:
            # Deduplicate words across all level expansions
            seen: set[str] = set()
            unique_words: list[str] = []
            for phrase in expansions:
                for word in phrase.split():
                    if word not in seen:
                        seen.add(word)
                        unique_words.append(word)
            parts.append(f"Suitable for: {' '.join(unique_words)}.")
    return " ".join(parts)


def _safe_list(val: Any) -> list[str]:  # noqa: ANN401
    """Coerce a catalog field to list[str], handling None / str / list gracefully."""
    if val is None:
        return []
    if isinstance(val, str):
        return [val] if val.strip() else []
    if isinstance(val, list):
        return [str(v) for v in val if v]
    return []


def _is_packaged_solution(name: str, url: str, description: str) -> bool:
    """Return True when a catalog item is out of scope for the assignment.

    The assignment limits recommendations to Individual Test Solutions only,
    excluding packaged job solutions and bundled offerings.
    """
    name_lower = name.lower()
    url_lower = url.lower()
    description_lower = description.lower()

    if url_lower.endswith("-solution/"):
        return True
    if name_lower.endswith(" solution"):
        return True
    if any(marker in name_lower for marker in _PACKAGED_DESCRIPTION_MARKERS):
        return True
    if any(marker in description_lower for marker in _PACKAGED_DESCRIPTION_MARKERS):
        return True
    return False


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------


def preprocess_catalog(raw_items: list[dict]) -> list[CatalogItem]:
    """Transform raw catalog dicts into validated CatalogItem objects.

    Items that fail Pydantic validation are skipped with a WARNING log.
    Returns only the successfully validated items.

    Args:
        raw_items: List of raw dicts from load_raw_catalog().

    Returns:
        List of validated CatalogItem instances.
    """
    valid: list[CatalogItem] = []
    skipped = 0

    for raw in raw_items:
        try:
            item = _process_one(raw)
            if item is not None:
                valid.append(item)
            else:
                skipped += 1
        except Exception as exc:  # noqa: BLE001 — broad catch so one bad item never crashes
            name = raw.get("name", "<unknown>")
            logger.warning("Unexpected error processing item", name=name, error=str(exc))
            skipped += 1

    logger.info(
        "Catalog preprocessing complete",
        loaded=len(valid),
        skipped=skipped,
        total=len(raw_items),
    )
    return valid


def _process_one(raw: dict) -> CatalogItem | None:
    """Process a single raw dict into a CatalogItem, or return None on failure."""
    # ------------------------------------------------------------------
    # Extract fields — use .get() with sensible defaults everywhere
    # ------------------------------------------------------------------
    entity_id: str = str(raw.get("id", raw.get("entity_id", ""))).strip()
    name: str = str(raw.get("name", "")).strip()
    url: str = str(raw.get("link", raw.get("url", ""))).strip()
    description: str = str(raw.get("description", "")).strip()

    if _is_packaged_solution(name, url, description):
        logger.info("Skipping packaged solution outside assignment scope", name=name, url=url)
        return None

    # Test type category names — real catalog uses 'keys' field
    raw_keys = raw.get("keys", raw.get("test_type", raw.get("test_types", raw.get("categories", []))))
    test_type_keys: list[str] = _safe_list(raw_keys)

    # Map category names → letter codes; skip unknown categories with a warning
    test_type_codes: list[str] = []
    for key in test_type_keys:
        code = TEST_TYPE_CODE_MAP.get(key)
        if code:
            test_type_codes.append(code)
        else:
            logger.debug("Unknown test type key — skipping code mapping", key=key, item=name)

    # Job levels and languages
    job_levels: list[str] = _safe_list(raw.get("job_levels", raw.get("job_level", [])))
    languages: list[str] = _safe_list(raw.get("languages", raw.get("language", [])))

    # Duration — real catalog uses 'duration_raw', fallback to 'duration' or 'assessment_length'
    duration_raw: str = str(raw.get("duration_raw", raw.get("assessment_length", raw.get("duration", "")))).strip()
    duration_minutes: int | None = _parse_duration(duration_raw)

    # Boolean flags
    remote_testing: bool = _normalize_bool(
        raw.get("remote_testing", raw.get("remote", False))
    )
    adaptive_irt: bool = _normalize_bool(
        raw.get("adaptive_irt", raw.get("adaptive", raw.get("irt", False)))
    )

    # Build embed text
    embed_text: str = _build_embed_text(name, description, test_type_keys, job_levels)

    # ------------------------------------------------------------------
    # Validate and construct the canonical item
    # ------------------------------------------------------------------
    try:
        return CatalogItem(
            entity_id=entity_id,
            name=name,
            url=url,
            description=description,
            test_type_keys=test_type_keys,
            test_type_codes=test_type_codes,
            job_levels=job_levels,
            languages=languages,
            duration_minutes=duration_minutes,
            duration_raw=duration_raw,
            remote_testing=remote_testing,
            adaptive_irt=adaptive_irt,
            embed_text=embed_text,
        )
    except ValidationError as exc:
        logger.warning(
            "Catalog item failed validation — skipping",
            name=name,
            entity_id=entity_id,
            errors=exc.errors(),
        )
        return None
