"""
Hard eval schema validator.
Every single API response — regardless of conversation state — must pass these.
A single failure means the automated evaluator rejects the submission entirely.
"""

import re
from dataclasses import dataclass


# ---------------------------------------------------------------------------
# All valid SHL catalog URLs — loaded once from the catalog
# In production this is loaded from the actual catalog JSON.
# The harness populates this set before running tests.
# ---------------------------------------------------------------------------
CATALOG_URLS: set[str] = set()


def load_catalog_urls(catalog_path: str) -> None:
    """Load all valid catalog URLs into the module-level set."""
    import json

    with open(catalog_path, "rb") as f:
        raw = f.read()
    data = json.loads(raw.decode("utf-8", errors="replace"), strict=False)
    CATALOG_URLS.update(d["link"] for d in data)


# ---------------------------------------------------------------------------
# Violation dataclass
# ---------------------------------------------------------------------------
@dataclass
class Violation:
    rule: str
    detail: str
    fatal: bool = True  # fatal = submission will score zero on hard evals


# ---------------------------------------------------------------------------
# Individual rule checks — each returns list[Violation]
# ---------------------------------------------------------------------------

def check_top_level_fields(response: dict) -> list[Violation]:
    """Response must have exactly reply, recommendations, end_of_conversation."""
    violations = []
    required = {"reply", "recommendations", "end_of_conversation"}

    for field in required:
        if field not in response:
            violations.append(Violation(
                rule="missing_required_field",
                detail=f"Field '{field}' missing from response",
                fatal=True,
            ))

    # Check for extra fields that break strict parsers
    extra = set(response.keys()) - required
    if extra:
        violations.append(Violation(
            rule="extra_fields",
            detail=f"Unexpected fields in response: {extra}",
            fatal=False,  # warning only — evaluator may tolerate
        ))

    return violations


def check_reply_field(response: dict) -> list[Violation]:
    """reply must be a non-empty string."""
    violations = []
    reply = response.get("reply")

    if not isinstance(reply, str):
        violations.append(Violation(
            rule="reply_wrong_type",
            detail=f"reply must be str, got {type(reply).__name__}",
            fatal=True,
        ))
    elif not reply.strip():
        violations.append(Violation(
            rule="reply_empty",
            detail="reply is empty string — must contain text",
            fatal=True,
        ))

    return violations


def check_recommendations_field(response: dict) -> list[Violation]:
    """
    recommendations must be a list (never null/None).
    When non-empty: 1-10 items, each with name, url, test_type as strings.
    """
    violations = []
    recs = response.get("recommendations")

    if recs is None:
        violations.append(Violation(
            rule="recommendations_null",
            detail="recommendations is null — must be [] (empty array) not null",
            fatal=True,
        ))
        return violations  # can't continue checking

    if not isinstance(recs, list):
        violations.append(Violation(
            rule="recommendations_wrong_type",
            detail=f"recommendations must be list, got {type(recs).__name__}",
            fatal=True,
        ))
        return violations

    if len(recs) > 10:
        violations.append(Violation(
            rule="recommendations_exceeds_10",
            detail=f"recommendations has {len(recs)} items — maximum is 10",
            fatal=True,
        ))

    for i, rec in enumerate(recs):
        violations.extend(_check_single_recommendation(rec, i))

    return violations


def _check_single_recommendation(rec: dict, index: int) -> list[Violation]:
    """Check a single recommendation object."""
    violations = []
    prefix = f"recommendations[{index}]"

    if not isinstance(rec, dict):
        violations.append(Violation(
            rule="recommendation_not_dict",
            detail=f"{prefix} is not an object",
            fatal=True,
        ))
        return violations

    # Required fields
    for field in ("name", "url", "test_type"):
        if field not in rec:
            violations.append(Violation(
                rule=f"recommendation_missing_{field}",
                detail=f"{prefix} missing required field '{field}'",
                fatal=True,
            ))
        elif not isinstance(rec[field], str):
            violations.append(Violation(
                rule=f"recommendation_{field}_wrong_type",
                detail=f"{prefix}.{field} must be str, got {type(rec[field]).__name__}",
                fatal=True,
            ))
        elif not rec[field].strip():
            violations.append(Violation(
                rule=f"recommendation_{field}_empty",
                detail=f"{prefix}.{field} is empty string",
                fatal=True,
            ))

    # URL format check
    url = rec.get("url", "")
    if isinstance(url, str) and url:
        if not url.startswith("https://www.shl.com/"):
            violations.append(Violation(
                rule="recommendation_url_wrong_domain",
                detail=f"{prefix}.url does not start with 'https://www.shl.com/': {url}",
                fatal=True,
            ))
        elif CATALOG_URLS and url not in CATALOG_URLS:
            violations.append(Violation(
                rule="recommendation_url_not_in_catalog",
                detail=f"{prefix}.url not found in SHL catalog: {url}",
                fatal=True,
            ))

    # test_type format check — must be one or more letter codes separated by commas
    test_type = rec.get("test_type", "")
    if isinstance(test_type, str) and test_type:
        valid_codes = {"A", "B", "C", "D", "E", "K", "P", "S"}
        codes = [c.strip() for c in test_type.split(",")]
        invalid = [c for c in codes if c not in valid_codes]
        if invalid:
            violations.append(Violation(
                rule="recommendation_invalid_test_type_code",
                detail=f"{prefix}.test_type contains unknown codes: {invalid}. Valid: {valid_codes}",
                fatal=False,  # warning — evaluator may accept unknown codes
            ))

    return violations


def check_end_of_conversation_field(response: dict) -> list[Violation]:
    """end_of_conversation must be a boolean."""
    violations = []
    eoc = response.get("end_of_conversation")

    if eoc is None and "end_of_conversation" in response:
        violations.append(Violation(
            rule="end_of_conversation_null",
            detail="end_of_conversation is null — must be true or false",
            fatal=True,
        ))
    elif not isinstance(eoc, bool):
        violations.append(Violation(
            rule="end_of_conversation_wrong_type",
            detail=f"end_of_conversation must be bool, got {type(eoc).__name__} with value {eoc!r}",
            fatal=True,
        ))

    return violations


def check_no_markdown_outside_reply(response: dict) -> list[Violation]:
    """
    The response JSON itself must not be wrapped in markdown fences.
    This checks that the raw response is clean JSON.
    This is checked on the raw string before parsing — so we accept
    the parsed dict here and just note if it was suspicious.
    (Full check happens in the harness on the raw response body.)
    """
    # Nothing to check on the parsed dict — this is a reminder for the harness
    return []


# ---------------------------------------------------------------------------
# Main validator
# ---------------------------------------------------------------------------

def validate_response(response: dict) -> list[Violation]:
    """
    Run all hard eval checks on a parsed response dict.
    Returns list of Violation objects. Empty list = pass.
    """
    violations = []
    violations.extend(check_top_level_fields(response))

    # Only proceed with field checks if top-level is sane
    if not any(v.rule == "missing_required_field" for v in violations):
        violations.extend(check_reply_field(response))
        violations.extend(check_recommendations_field(response))
        violations.extend(check_end_of_conversation_field(response))

    return violations


def is_hard_eval_pass(violations: list[Violation]) -> bool:
    """True if no fatal violations."""
    return not any(v.fatal for v in violations)


def format_violations(violations: list[Violation]) -> str:
    """Human-readable violation report."""
    if not violations:
        return "[OK] All schema checks passed"

    lines = []
    fatal = [v for v in violations if v.fatal]
    warnings = [v for v in violations if not v.fatal]

    if fatal:
        lines.append(f"FATAL ({len(fatal)} violations — hard eval FAIL):")
        for v in fatal:
            lines.append(f"  [FAIL] [{v.rule}] {v.detail}")

    if warnings:
        lines.append(f"WARNINGS ({len(warnings)} — may affect score):")
        for v in warnings:
            lines.append(f"  [WARN] [{v.rule}] {v.detail}")

    return "\n".join(lines)