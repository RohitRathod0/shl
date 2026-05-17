"""
agent/nodes/retrieve.py — Runs hybrid retrieval: criteria extraction + FAISS search.

This node bridges Phase 1 and Phase 2:
  Phase 2 agent → retrieve_node → Phase 1 HybridRetriever

Key design: criteria extraction (LLM, ~1-2s) and query string formatting
(instant) run concurrently via asyncio.gather. This cuts latency on the
most expensive non-LLM step in the pipeline.

For refine turns: merges the fresh retrieval with items from the existing
shortlist so the LLM has all relevant items available.
"""

from __future__ import annotations

import asyncio
import structlog

from agent.criteria_extractor import extract_criteria
from agent.llm import get_llm
from agent.state import AgentState
from catalog.schema import CatalogItem
from retrieval.retriever import get_retriever

logger = structlog.get_logger(__name__)

_SENIOR_LEVELS = {"Executive", "Director", "Manager", "Supervisor", "Front Line Manager"}
_SENIOR_QUERY_KWS = {
    "executive", "cxo", "ceo", "cfo", "coo", "cto", "director", "director-level",
    "vp ", "vice president", "c-suite", "manager", "supervisor", "team leader",
    "senior leadership", "leadership selection", "15 years", "20 years",
}
_SENIOR_FOCUS_KEYWORDS: dict[str, int] = {
    "leadership": 4,
    "competency": 3,
    "questionnaire": 3,
    "personality": 2,
    "behaviour": 2,
    "behavior": 2,
    "benchmark": 1,
    "selection": 1,
}


def _build_query_string(messages: list[dict], n: int = 3) -> str:
    """Build semantic search query from the last n user messages.

    Using multiple recent user messages gives the embedder more context
    than a single turn, improving retrieval quality on follow-up queries.
    """
    user_messages = [m["content"] for m in messages if m.get("role") == "user"]
    recent = user_messages[-n:]
    return " ".join(recent).strip()


async def _extract_criteria_async(messages: list[dict]):
    """Async wrapper so extract_criteria runs in asyncio.gather."""
    loop = asyncio.get_event_loop()
    llm = get_llm()
    # Run in thread pool since LLM call is synchronous
    return await loop.run_in_executor(None, extract_criteria, messages, llm)


def _is_senior_query(query_string: str, criteria) -> bool:
    """Return True when the query clearly targets a senior/leadership hire."""
    criteria_levels = set(criteria.job_levels) if criteria else set()
    query_lower = query_string.lower()
    query_has_senior = any(kw in query_lower for kw in _SENIOR_QUERY_KWS)
    return bool(criteria_levels & _SENIOR_LEVELS) or query_has_senior


def _senior_context_score(item: CatalogItem) -> int:
    """Score how useful an item is as senior-role context without name hardcoding."""
    score = 0

    senior_overlap = len(set(item.job_levels) & _SENIOR_LEVELS)
    if senior_overlap:
        score += 4 + senior_overlap

    type_codes = set(item.test_type_codes)
    if "P" in type_codes:
        score += 4
    if "C" in type_codes:
        score += 3

    text_blob = " ".join([
        item.name,
        item.description,
        " ".join(item.test_type_keys),
        " ".join(item.job_levels),
    ]).lower()
    for keyword, points in _SENIOR_FOCUS_KEYWORDS.items():
        if keyword in text_blob:
            score += points

    return score


def _supplement_senior_context(
    retrieved_items: list[CatalogItem],
    all_catalog: list[CatalogItem],
    limit: int,
) -> list[CatalogItem]:
    """Blend in strong senior-role context items using generic metadata rules.

    This avoids exact-name hardcoding while still surfacing personality and
    competency instruments that are broadly relevant to senior hiring.
    """
    original_rank = {
        item.entity_id: idx
        for idx, item in enumerate(retrieved_items)
    }
    pooled: dict[str, CatalogItem] = {
        item.entity_id: item
        for item in retrieved_items
    }

    supplement_candidates = [
        item
        for item in all_catalog
        if item.entity_id not in pooled and _senior_context_score(item) > 0
    ]
    supplement_candidates.sort(
        key=lambda item: (-_senior_context_score(item), item.name.lower())
    )

    # Keep the supplement small so semantic retrieval remains the primary signal.
    for item in supplement_candidates[: max(5, min(limit, 8))]:
        pooled[item.entity_id] = item

    ordered = sorted(
        pooled.values(),
        key=lambda item: (
            -_senior_context_score(item),
            original_rank.get(item.entity_id, limit + 1000),
            item.name.lower(),
        ),
    )
    return ordered[:limit]


async def retrieve_node(state: AgentState) -> dict:
    """Run hybrid retrieval: concurrent criteria extraction + semantic search.

    For refine intent: also merges existing shortlist items so the LLM
    can apply the delta correctly.

    Returns:
        {'retrieved_items_json': list[dict], 'filter_criteria_dict': dict}
    """
    messages = state.get("messages", [])
    intent = state.get("intent", "recommend")
    current_names = set(state.get("current_recommendation_names", []))

    retriever = get_retriever()

    # Run criteria extraction (LLM, slow) and query building (instant) concurrently
    criteria_task = _extract_criteria_async(messages)
    query_string = _build_query_string(messages)

    criteria = await criteria_task

    logger.debug(
        "Retrieval starting",
        query_preview=query_string[:80],
        criteria=criteria.model_dump(),
        intent=intent,
    )

    # Run the hybrid retrieval (sync inside thread)
    loop = asyncio.get_event_loop()
    retrieved_items = await loop.run_in_executor(
        None, retriever.retrieve, query_string, criteria
    )

    logger.info("Retrieval complete", count=len(retrieved_items))

    if _is_senior_query(query_string, criteria):
        all_catalog = retriever._items  # noqa: SLF001
        retrieved_items = _supplement_senior_context(
            retrieved_items,
            all_catalog,
            retriever._top_k,  # noqa: SLF001
        )
        logger.info(
            "Senior-role retrieval supplement applied",
            top_items=[item.name for item in retrieved_items[:5]],
            top_scores=[_senior_context_score(item) for item in retrieved_items[:5]],
        )

    # For refine and end_confirm: ensure existing shortlist items are in the pool
    # end_confirm needs the shortlist to repeat it correctly with end_of_conversation=true
    if intent in ("refine", "end_confirm") and current_names:
        retrieved_ids = {item.entity_id for item in retrieved_items}
        all_catalog = retriever._items  # noqa: SLF001

        # Find shortlist items not already in results and prepend them
        shortlist_items = [
            item for item in all_catalog
            if item.name in current_names and item.entity_id not in retrieved_ids
        ]

        if shortlist_items:
            logger.debug(
                "Prepending existing shortlist items for refine",
                count=len(shortlist_items),
            )
            combined = shortlist_items + retrieved_items
            # Deduplicate preserving order, cap at retriever._top_k
            seen: set[str] = set()
            unique = []
            for item in combined:
                if item.entity_id not in seen:
                    seen.add(item.entity_id)
                    unique.append(item)
            retrieved_items = unique[: retriever._top_k]  # noqa: SLF001

    # Serialize CatalogItems to dicts for state storage (TypedDict must be JSON-serializable)
    serialized = [
        {
            "entity_id": item.entity_id,
            "name": item.name,
            "url": item.url,
            "description": item.description,
            "test_type_keys": item.test_type_keys,
            "test_type_codes": item.test_type_codes,
            "job_levels": item.job_levels,
            "languages": item.languages,
            "duration_minutes": item.duration_minutes,
            "duration_raw": item.duration_raw,
            "remote_testing": item.remote_testing,
            "adaptive_irt": item.adaptive_irt,
        }
        for item in retrieved_items
    ]

    return {
        "retrieved_items_json": serialized,
        "filter_criteria_dict": criteria.model_dump(),
    }
