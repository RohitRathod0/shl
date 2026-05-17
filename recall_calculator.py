"""
Recall@10 calculator.

Recall@K = (relevant items in top K) / (total relevant items for query)
Mean Recall@K = average across all conversations

Matching strategy:
  1. Exact URL match (primary — URLs are canonical identifiers)
  2. Exact name match (fallback — in case agent uses different URL format)
  3. Name substring match (fuzzy fallback — catches minor name variations)

We use URL as primary because the assignment scoring is based on catalog items,
and URL is the unique identifier in the catalog.
"""

from dataclasses import dataclass
from expected_outputs import Conversation, ExpectedItem


@dataclass
class RecallResult:
    conversation_id: str
    relevant_count: int                # total expected items
    found_count: int                   # how many were in recommendations
    recall_at_k: float                 # found / relevant
    found_items: list[str]             # names of found items
    missed_items: list[str]            # names of missed items
    hallucinated_items: list[str]      # items in recs not in expected (not penalized in Recall but noted)


def _normalize_url(url: str) -> str:
    """Strip trailing slash for comparison."""
    return url.rstrip("/").lower()


def _match_item(expected: ExpectedItem, recommendations: list[dict]) -> bool:
    """
    Check if an expected item appears in the recommendations list.
    Uses URL match first, then name match.
    """
    expected_url_norm = _normalize_url(expected.url)
    expected_name_lower = expected.name.lower().strip()

    for rec in recommendations:
        # Primary: URL match
        rec_url = rec.get("url", "")
        if rec_url and _normalize_url(rec_url) == expected_url_norm:
            return True

        # Fallback: exact name match
        rec_name = rec.get("name", "").lower().strip()
        if rec_name == expected_name_lower:
            return True

        # Fuzzy fallback: significant substring overlap
        # Handles cases where agent truncates or reformats names
        if len(expected_name_lower) > 10 and len(rec_name) > 10:
            # Check if 80% of expected name words appear in rec name
            expected_words = set(expected_name_lower.split())
            rec_words = set(rec_name.split())
            overlap = expected_words & rec_words
            if len(overlap) / len(expected_words) >= 0.8:
                return True

    return False


def compute_recall(
    conversation: Conversation,
    final_recommendations: list[dict],
    k: int = 10,
) -> RecallResult:
    """
    Compute Recall@K for a single conversation.

    Args:
        conversation: The conversation with expected shortlist
        final_recommendations: The actual recommendations from the agent's
                               end_of_conversation=True response
        k: The K in Recall@K (default 10 as per assignment)

    Returns:
        RecallResult with all details
    """
    expected = conversation.final_shortlist
    top_k_recs = final_recommendations[:k]

    found = []
    missed = []

    for item in expected:
        if _match_item(item, top_k_recs):
            found.append(item.name)
        else:
            missed.append(item.name)

    # Identify hallucinated items (in recs but not in expected)
    # These are not penalized in Recall@K but are important quality signals
    expected_urls_norm = {_normalize_url(e.url) for e in expected}
    expected_names_lower = {e.name.lower().strip() for e in expected}

    hallucinated = []
    for rec in top_k_recs:
        rec_url_norm = _normalize_url(rec.get("url", ""))
        rec_name_lower = rec.get("name", "").lower().strip()

        url_match = rec_url_norm in expected_urls_norm
        name_match = rec_name_lower in expected_names_lower

        if not url_match and not name_match:
            hallucinated.append(rec.get("name", rec.get("url", "UNKNOWN")))

    relevant_count = len(expected)
    found_count = len(found)
    recall = found_count / relevant_count if relevant_count > 0 else 0.0

    return RecallResult(
        conversation_id=conversation.id,
        relevant_count=relevant_count,
        found_count=found_count,
        recall_at_k=recall,
        found_items=found,
        missed_items=missed,
        hallucinated_items=hallucinated,
    )


def compute_mean_recall(results: list[RecallResult]) -> float:
    """Mean Recall@K across all conversations."""
    if not results:
        return 0.0
    return sum(r.recall_at_k for r in results) / len(results)


def format_recall_report(results: list[RecallResult]) -> str:
    """Human-readable Recall@10 report."""
    lines = ["=" * 60, "RECALL@10 REPORT", "=" * 60]

    for r in results:
        status = "[OK]" if r.recall_at_k == 1.0 else ("~" if r.recall_at_k >= 0.5 else "[FAIL]")
        lines.append(
            f"\n{status} {r.conversation_id}: {r.recall_at_k:.2f} "
            f"({r.found_count}/{r.relevant_count})"
        )

        if r.found_items:
            lines.append(f"  Found    : {', '.join(r.found_items)}")
        if r.missed_items:
            lines.append(f"  MISSED   : {', '.join(r.missed_items)}")
        if r.hallucinated_items:
            lines.append(f"  Extra recs (not in expected): {', '.join(r.hallucinated_items)}")

    mean = compute_mean_recall(results)
    lines.append("\n" + "=" * 60)
    lines.append(f"MEAN RECALL@10: {mean:.4f} ({mean * 100:.1f}%)")

    # Grade interpretation
    if mean >= 0.9:
        lines.append("Grade: EXCELLENT — very likely to score high on holdout set")
    elif mean >= 0.7:
        lines.append("Grade: GOOD — some misses, iterate on retrieval and prompts")
    elif mean >= 0.5:
        lines.append("Grade: FAIR — significant misses, check system prompt and filter logic")
    else:
        lines.append("Grade: POOR — retrieval or prompt engineering needs major work")

    lines.append("=" * 60)
    return "\n".join(lines)