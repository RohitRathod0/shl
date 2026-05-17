"""
tests/test_retrieval.py — Integration tests for hybrid retrieval and API endpoints.
"""

import pytest
from httpx import AsyncClient

from catalog.schema import CatalogItem
from retrieval.hard_filter import FilterCriteria
from retrieval.retriever import HybridRetriever


# ---------------------------------------------------------------------------
# Retrieval Engine Tests
# ---------------------------------------------------------------------------

def test_java_developer_query(retriever: HybridRetriever) -> None:
    """Semantic match for Java development concepts."""
    results = retriever.retrieve("Java developer backend engineer Spring SQL")
    
    assert len(results) > 0
    # At least one of the top results should mention Java in its name or description
    found_java = any(
        "java" in item.name.lower() or "java" in item.description.lower()
        for item in results
    )
    assert found_java, "Did not retrieve any Java-related assessments"


def test_personality_leadership_query(retriever: HybridRetriever) -> None:
    """Semantic match for known flagship products."""
    results = retriever.retrieve("senior leadership executive personality assessment")
    
    assert len(results) > 0
    # OPQ32r is SHL's flagship personality tool
    found_opq = any("opq" in item.name.lower() for item in results)
    assert found_opq, "OPQ not found in leadership personality search"


def test_contact_center_query(retriever: HybridRetriever) -> None:
    """Domain-specific terminology."""
    results = retriever.retrieve("contact centre customer service entry level inbound calls")
    
    assert len(results) > 0
    found_cc = any(
        "contact" in item.name.lower() or "customer" in item.name.lower()
        for item in results
    )
    assert found_cc, "Contact center/customer service not found"


def test_results_count_within_top_k(retriever: HybridRetriever) -> None:
    results = retriever.retrieve("software engineer Python")
    assert 1 <= len(results) <= retriever._top_k


def test_all_results_are_catalog_items(retriever: HybridRetriever) -> None:
    results = retriever.retrieve("graduate numerical reasoning")
    for item in results:
        assert isinstance(item, CatalogItem)
        assert item.url.startswith("https://www.shl.com/")
        assert not item.url.endswith("-solution/")


def test_filter_plus_semantic(retriever: HybridRetriever) -> None:
    """Hybrid approach: hard filter then semantic ranking."""
    criteria = FilterCriteria(job_levels=["Entry-Level"])
    results = retriever.retrieve("customer service agent", criteria)
    
    assert len(results) > 0
    for item in results:
        levels_lower = [lvl.lower() for lvl in item.job_levels]
        assert "entry-level" in levels_lower


# ---------------------------------------------------------------------------
# API Endpoint Tests
# ---------------------------------------------------------------------------

@pytest.mark.asyncio
async def test_health_endpoint(test_client: AsyncClient) -> None:
    for path in ("/health", "/api/v1/health"):
        response = await test_client.get(path)
        assert response.status_code == 200
        assert response.json() == {"status": "ok"}


@pytest.mark.asyncio
async def test_chat_endpoint_invalid_schema_returns_422(test_client: AsyncClient) -> None:
    # Missing 'messages' list entirely
    payload = {"query": "help"}
    for path in ("/chat", "/api/v1/chat"):
        response = await test_client.post(path, json=payload)
        assert response.status_code == 422


@pytest.mark.asyncio
async def test_chat_endpoint_rejects_more_than_8_total_messages(test_client: AsyncClient) -> None:
    payload = {
        "messages": [
            {"role": "user", "content": "u1"},
            {"role": "assistant", "content": "a1"},
            {"role": "user", "content": "u2"},
            {"role": "assistant", "content": "a2"},
            {"role": "user", "content": "u3"},
            {"role": "assistant", "content": "a3"},
            {"role": "user", "content": "u4"},
            {"role": "assistant", "content": "a4"},
            {"role": "user", "content": "u5"},
        ]
    }
    response = await test_client.post("/chat", json=payload)
    assert response.status_code == 422


@pytest.mark.asyncio
async def test_chat_endpoint_returns_valid_schema(test_client: AsyncClient) -> None:
    """POST /chat returns HTTP 200 with a schema-valid response (Phase 2)."""
    import os
    if not os.getenv("GEMINI_API_KEY", ""):
        pytest.skip("GEMINI_API_KEY not set — skipping live chat test")

    payload = {
        "messages": [
            {"role": "user", "content": "I need an assessment for a Java developer"}
        ]
    }
    for path in ("/chat", "/api/v1/chat"):
        response = await test_client.post(path, json=payload)
        assert response.status_code == 200

        data = response.json()
        assert "reply" in data
        assert "recommendations" in data
        assert "end_of_conversation" in data
        assert isinstance(data["reply"], str)
        assert isinstance(data["recommendations"], list)
        assert isinstance(data["end_of_conversation"], bool)

        for rec in data["recommendations"]:
            assert rec["url"].startswith("https://www.shl.com/")
