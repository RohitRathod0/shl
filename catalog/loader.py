"""
catalog/loader.py — Raw JSON file loading, nothing more.

Single responsibility: read bytes from disk, strip invalid control characters
that cause json.loads to fail, parse, and return a list of raw dicts.

This module does NOT validate or transform data — that is the preprocessor's job.
Keeping the two concerns separate makes each unit testable in isolation.

Known issue in the source file:
  Some catalog entries contain control characters in the range \\x00–\\x1f
  (other than tab \\x09, newline \\x0a, carriage-return \\x0d which are valid JSON).
  The regex below strips those characters before parsing.
"""

import json
import re
import structlog

logger = structlog.get_logger(__name__)

# Control characters that are invalid inside JSON strings.
# We keep \\x09 (tab), \\x0a (LF), \\x0d (CR) because they are valid in JSON.
_INVALID_CTRL_RE = re.compile(r"[\x00-\x08\x0b\x0c\x0e-\x1f]")


def load_raw_catalog(path: str) -> list[dict]:
    """Load the SHL catalog JSON file and return a list of raw dicts.

    Args:
        path: Filesystem path to the catalog JSON file.

    Returns:
        List of raw catalog dicts (one per assessment).

    Raises:
        ValueError: If the file is not found or JSON parsing fails after cleaning.
    """
    logger.info("Loading raw catalog", path=path)

    try:
        with open(path, encoding="utf-8", errors="replace") as fh:
            raw_content = fh.read()
    except FileNotFoundError as exc:
        raise ValueError(
            f"Catalog file not found at '{path}'. "
            "Place the SHL catalog JSON at the configured CATALOG_PATH."
        ) from exc

    # Strip control characters that make json.loads raise JSONDecodeError
    cleaned = _INVALID_CTRL_RE.sub("", raw_content)

    try:
        data = json.loads(cleaned)
    except json.JSONDecodeError as exc:
        logger.error(
            "JSON parse failed after cleaning",
            path=path,
            position=exc.pos,
            line=exc.lineno,
            col=exc.colno,
        )
        raise ValueError(
            f"Could not parse catalog JSON at '{path}' "
            f"(error at line {exc.lineno}, col {exc.colno}): {exc.msg}"
        ) from exc

    # The catalog may be a top-level list or wrapped in a key
    if isinstance(data, list):
        items = data
    elif isinstance(data, dict):
        # Try common wrapper keys
        for key in ("products", "assessments", "items", "data", "results"):
            if key in data and isinstance(data[key], list):
                items = data[key]
                break
        else:
            # Last resort: take the first list-valued key
            list_keys = [k for k, v in data.items() if isinstance(v, list)]
            if list_keys:
                items = data[list_keys[0]]
                logger.warning(
                    "No known wrapper key found; using first list key",
                    key=list_keys[0],
                )
            else:
                raise ValueError(
                    f"Unexpected catalog JSON structure at '{path}': "
                    "expected a top-level list or dict with a list value."
                )
    else:
        raise ValueError(
            f"Unexpected catalog JSON structure at '{path}': "
            f"top-level type is {type(data).__name__}, expected list or dict."
        )

    logger.info("Raw catalog loaded", item_count=len(items), path=path)
    return items
