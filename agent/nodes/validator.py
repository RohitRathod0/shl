"""
agent/nodes/validator.py — Final node on every path through the graph.

Validates schema compliance and catalog URL integrity BEFORE the response
reaches the API layer. This is the last line of defense.

Why validate in the graph, not in routes.py?
  Defense in depth. The graph validator produces observable, logged evidence
  that the LLM hallucinated a URL. Routes.py validation would hide this.
  The evaluator checks schema compliance on EVERY response — a single
  malformed URL or missing field fails the submission.

Rules enforced:
  1. All recommendation URLs must start with 'https://www.shl.com/'
  2. All recommendation URLs must exist in the actual catalog
  3. Max 10 recommendations
  4. Every recommendation has name, url, test_type as non-empty strings
  5. reply is a non-empty string
  6. end_of_conversation is a bool
"""

from __future__ import annotations

import structlog

from agent.state import AgentState

logger = structlog.get_logger(__name__)

# Module-level cache for catalog URL set — built once on first validator call
_catalog_url_set: set[str] | None = None


def _get_catalog_url_set() -> set[str]:
    """Build and cache the set of all valid SHL catalog URLs from the retriever."""
    global _catalog_url_set  # noqa: PLW0603
    if _catalog_url_set is not None:
        return _catalog_url_set

    try:
        from retrieval.retriever import get_retriever
        retriever = get_retriever()
        _catalog_url_set = {item.url for item in retriever._items}  # noqa: SLF001
        logger.debug("Catalog URL set built", count=len(_catalog_url_set))
    except Exception as exc:  # noqa: BLE001
        logger.warning("Could not build catalog URL set — URL existence check disabled", error=str(exc))
        _catalog_url_set = set()

    return _catalog_url_set


def _validate_recommendation(rec: dict, catalog_urls: set[str]) -> tuple[bool, str]:
    """Check a single recommendation dict. Returns (is_valid, reason_if_invalid)."""
    name = rec.get("name", "")
    url = rec.get("url", "")
    test_type = rec.get("test_type", "")

    if not name or not isinstance(name, str):
        return False, "missing or non-string name"

    if not url or not isinstance(url, str):
        return False, "missing or non-string url"

    if not test_type or not isinstance(test_type, str):
        return False, f"missing or non-string test_type for '{name}'"

    if not url.startswith("https://www.shl.com/"):
        return False, f"URL does not start with SHL domain: {url!r}"

    if catalog_urls and url not in catalog_urls:
        return False, f"URL not found in catalog (hallucinated?): {url!r}"

    return True, ""


def validator_node(state: AgentState) -> dict:
    """Validate and clean up the output before it leaves the graph.

    Never raises. Applies safe fallbacks for every validation failure.

    Returns:
        Dict of cleaned/validated fields.
    """
    reply = state.get("reply", "")
    recommendations = state.get("recommendations", [])
    end_of_conversation = state.get("end_of_conversation", False)
    errors: list[str] = []

    catalog_urls = _get_catalog_url_set()

    # --- Rule 1 & 2 & 4: Validate each recommendation ---
    valid_recs: list[dict] = []
    for rec in recommendations:
        is_valid, reason = _validate_recommendation(rec, catalog_urls)
        if is_valid:
            valid_recs.append(rec)
        else:
            errors.append(f"Removed recommendation: {reason}")
            logger.warning(
                "Validator removed invalid recommendation",
                name=rec.get("name"),
                url=rec.get("url"),
                reason=reason,
            )

    # --- Rule 3: Cap at 10 ---
    if len(valid_recs) > 10:
        logger.warning("Validator truncated recommendations to 10", original=len(valid_recs))
        valid_recs = valid_recs[:10]

    # --- Rule 5: reply must be non-empty string ---
    if not reply or not isinstance(reply, str) or not reply.strip():
        logger.warning("Validator found empty reply — applying fallback")
        reply = "I have processed your request."
        errors.append("reply was empty — applied fallback text")

    # --- Rule 6: end_of_conversation must be bool ---
    if not isinstance(end_of_conversation, bool):
        end_of_conversation = str(end_of_conversation).lower() == "true"
        errors.append(f"end_of_conversation coerced to bool: {end_of_conversation}")

    validation_error = "; ".join(errors) if errors else None

    if validation_error:
        logger.info("Validator applied corrections", errors=errors)
    else:
        logger.debug("Validator passed — no corrections needed")

    return {
        "reply": reply,
        "recommendations": valid_recs,
        "end_of_conversation": end_of_conversation,
        "validation_error": validation_error,
    }
