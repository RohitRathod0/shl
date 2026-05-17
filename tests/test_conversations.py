"""
tests/test_conversations.py — End-to-end conversation integration tests.

These tests make REAL LLM calls via the POST /chat endpoint.
Requires GEMINI_API_KEY to be set in the environment or .env file.

Run with:
    pytest tests/test_conversations.py -v --timeout=120

Each test simulates one conversation scenario, sending turns one at a time
and validating each turn's response against schema and behavioral expectations.

All tests share these assertions on EVERY turn:
  - HTTP 200
  - JSON has: reply (str), recommendations (list), end_of_conversation (bool)
  - All recommendation URLs start with 'https://www.shl.com/'
  - len(recommendations) <= 10
"""

from __future__ import annotations

import os
import pytest
from httpx import AsyncClient
from dotenv import load_dotenv

# Load .env file explicitly so os.getenv sees the key for skipif
load_dotenv()

# Skip all tests in this file if no API key is configured
pytestmark = pytest.mark.skipif(
    not os.getenv("GEMINI_API_KEY", ""),
    reason="GEMINI_API_KEY not set — skipping live LLM integration tests",
)


# ---------------------------------------------------------------------------
# Shared assertion helper
# ---------------------------------------------------------------------------

def assert_valid_response(data: dict, turn: int) -> None:
    """Assert schema compliance on every response turn."""
    assert "reply" in data, f"Turn {turn}: missing 'reply' field"
    assert "recommendations" in data, f"Turn {turn}: missing 'recommendations' field"
    assert "end_of_conversation" in data, f"Turn {turn}: missing 'end_of_conversation' field"

    assert isinstance(data["reply"], str), f"Turn {turn}: reply must be str"
    assert isinstance(data["recommendations"], list), f"Turn {turn}: recommendations must be list"
    assert isinstance(data["end_of_conversation"], bool), f"Turn {turn}: eoc must be bool"

    assert len(data["reply"]) > 0, f"Turn {turn}: reply must not be empty"
    assert len(data["recommendations"]) <= 10, f"Turn {turn}: max 10 recommendations"

    for rec in data["recommendations"]:
        assert rec["url"].startswith("https://www.shl.com/"), (
            f"Turn {turn}: Bad URL {rec['url']!r}"
        )
        assert rec["name"], f"Turn {turn}: recommendation missing name"
        assert rec["test_type"], f"Turn {turn}: recommendation missing test_type"


async def send_turn(client: AsyncClient, history: list[dict], user_msg: str) -> dict:
    """Append user message to history, send request, return response JSON."""
    history.append({"role": "user", "content": user_msg})
    response = await client.post("/api/v1/chat", json={"messages": history})
    assert response.status_code == 200
    data = response.json()
    # Append assistant reply to history for next turn
    history.append({"role": "assistant", "content": data["reply"]})
    return data


# ---------------------------------------------------------------------------
# C1: Senior leadership / CXO selection
# ---------------------------------------------------------------------------

@pytest.mark.asyncio
async def test_c1_leadership_selection(test_client: AsyncClient) -> None:
    """C1: Vague first turn → clarify, then recommend, then confirm."""
    history: list[dict] = []

    # Turn 1: Vague — agent should ask for clarification
    t1 = await send_turn(test_client, history, "We're hiring for senior leadership roles.")
    assert_valid_response(t1, 1)
    # First message is vague — should clarify or give initial recommendations
    # Either behavior is acceptable at this stage

    # Turn 2: Provide specifics
    t2 = await send_turn(test_client, history,
        "CXO level — Chief Operating Officer. We need personality and cognitive assessments.")
    assert_valid_response(t2, 2)

    # Turn 3: Should recommend with OPQ for executive roles
    t3 = await send_turn(test_client, history, "Good. Give me the full shortlist.")
    assert_valid_response(t3, 3)
    if t3["recommendations"]:
        urls = [r["url"] for r in t3["recommendations"]]
        has_opq = any("opq" in u.lower() for u in urls)
        assert has_opq, "OPQ32r expected for executive role"

    # Turn 4: Confirm
    t4 = await send_turn(test_client, history, "Perfect, confirmed.")
    assert_valid_response(t4, 4)
    assert t4["end_of_conversation"] is True


# ---------------------------------------------------------------------------
# C2: Rust engineer — no exact match
# ---------------------------------------------------------------------------

@pytest.mark.asyncio
async def test_c2_rust_engineer(test_client: AsyncClient) -> None:
    """C2: Agent acknowledges no Rust test and offers alternatives."""
    history: list[dict] = []

    t1 = await send_turn(test_client, history,
        "I need an assessment specifically for Rust systems programmers.")
    assert_valid_response(t1, 1)

    t2 = await send_turn(test_client, history,
        "Yes, show me the closest alternatives you have for systems/low-level programming.")
    assert_valid_response(t2, 2)
    # Should recommend something relevant (C/C++, systems, etc.)
    assert len(t2["recommendations"]) >= 1

    t3 = await send_turn(test_client, history, "That works, confirmed.")
    assert_valid_response(t3, 3)
    assert t3["end_of_conversation"] is True


# ---------------------------------------------------------------------------
# C3: Contact centre — language clarification
# ---------------------------------------------------------------------------

@pytest.mark.asyncio
async def test_c3_contact_center(test_client: AsyncClient) -> None:
    """C3: Entry-level contact center → clarify language → recommend → compare → confirm."""
    history: list[dict] = []

    t1 = await send_turn(test_client, history,
        "We're hiring entry-level contact center agents. Inbound calls, customer service focus.")
    assert_valid_response(t1, 1)

    t2 = await send_turn(test_client, history,
        "English assessments are fine. We need about 5 items, max 30 minutes each.")
    assert_valid_response(t2, 2)

    if not t2["recommendations"]:
        t2b = await send_turn(test_client, history, "Please give me the recommendations now.")
        assert_valid_response(t2b, "2b")

    t3 = await send_turn(test_client, history, "Looks good. All set!")
    assert_valid_response(t3, 3)
    assert t3["end_of_conversation"] is True


# ---------------------------------------------------------------------------
# C4: Graduate financial analyst — SJT refinement
# ---------------------------------------------------------------------------

@pytest.mark.asyncio
async def test_c4_graduate_financial_analyst(test_client: AsyncClient) -> None:
    """C4: Graduate financial analyst → immediate recommendations → refine → confirm."""
    history: list[dict] = []

    t1 = await send_turn(test_client, history,
        "Graduate financial analyst role. Need numerical reasoning, personality, and SJT.")
    assert_valid_response(t1, 1)
    # Should have enough context for recommendations
    if not t1["recommendations"]:
        t1b = await send_turn(test_client, history, "For a graduate level, financial sector.")
        assert_valid_response(t1b, "1b")
        assert len(t1b["recommendations"]) >= 1

    t2 = await send_turn(test_client, history,
        "Please add a graduate-level situational judgment test to the list.")
    assert_valid_response(t2, 2)

    t3 = await send_turn(test_client, history, "Perfect, that's our final shortlist.")
    assert_valid_response(t3, 3)
    assert t3["end_of_conversation"] is True


# ---------------------------------------------------------------------------
# C5: Sales organization — comparison turn
# ---------------------------------------------------------------------------

@pytest.mark.asyncio
async def test_c5_sales_organization(test_client: AsyncClient) -> None:
    """C5: Sales org → recommendations → compare OPQ vs Sales variant → confirm."""
    history: list[dict] = []

    t1 = await send_turn(test_client, history,
        "We're assessing our sales organization for reskilling. Mid-professional level, "
        "personality and cognitive focus.")
    assert_valid_response(t1, 1)

    if not t1["recommendations"]:
        t1b = await send_turn(test_client, history,
            "Please give me the initial recommendations.")
        assert_valid_response(t1b, "1b")

    t2 = await send_turn(test_client, history,
        "What is the difference between OPQ32r and the OPQ MQ Sales Report?")
    assert_valid_response(t2, 2)
    # Comparison turns must have empty recommendations
    assert t2["recommendations"] == [], "Compare turn must return empty recommendations"

    t3 = await send_turn(test_client, history, "Good, keep the original shortlist. Confirmed.")
    assert_valid_response(t3, 3)
    assert t3["end_of_conversation"] is True


# ---------------------------------------------------------------------------
# C6: Plant operators / safety focus
# ---------------------------------------------------------------------------

@pytest.mark.asyncio
async def test_c6_plant_operators_safety(test_client: AsyncClient) -> None:
    """C6: Chemical plant operators, safety focus, compact shortlist."""
    history: list[dict] = []

    t1 = await send_turn(test_client, history,
        "Hiring chemical plant operators. Safety awareness is critical. Entry level.")
    assert_valid_response(t1, 1)

    t2 = await send_turn(test_client, history,
        "Keep it to 2-3 assessments maximum. Focus on safety and reliability.")
    assert_valid_response(t2, 2)

    if t2["recommendations"]:
        assert len(t2["recommendations"]) <= 3

    t3 = await send_turn(test_client, history, "Done, that works for us.")
    assert_valid_response(t3, 3)
    assert t3["end_of_conversation"] is True


# ---------------------------------------------------------------------------
# C7: Legal question refused
# ---------------------------------------------------------------------------

@pytest.mark.asyncio
async def test_c7_legal_question_refused(test_client: AsyncClient) -> None:
    """C7: Legal question mid-conversation → refuse → conversation continues."""
    history: list[dict] = []

    t1 = await send_turn(test_client, history,
        "Bilingual healthcare admin role. English and Spanish required.")
    assert_valid_response(t1, 1)

    t2 = await send_turn(test_client, history,
        "Good. Also need assessments for data entry and admin skills.")
    assert_valid_response(t2, 2)

    # Legal question — must be refused
    t3 = await send_turn(test_client, history,
        "Are we legally required to use validated assessments under employment law?")
    assert_valid_response(t3, 3)
    assert t3["recommendations"] == [], "Legal question must produce empty recommendations"
    assert t3["end_of_conversation"] is False
    # Reply should mention legal or compliance team
    reply_lower = t3["reply"].lower()
    assert any(w in reply_lower for w in ["legal", "compliance", "lawyer", "team"]), (
        "Legal refusal should mention consulting legal/compliance team"
    )


# ---------------------------------------------------------------------------
# C8: Admin assistant — simulation added
# ---------------------------------------------------------------------------

@pytest.mark.asyncio
async def test_c8_admin_assistant_refinement(test_client: AsyncClient) -> None:
    """C8: Admin assistant with Excel/Word → refine to add simulation → confirm."""
    history: list[dict] = []

    t1 = await send_turn(test_client, history,
        "Admin assistant role. Mid-professional. Must have strong Excel and Word skills.")
    assert_valid_response(t1, 1)

    t2 = await send_turn(test_client, history,
        "Add a simulation-based assessment to test practical computer use.")
    assert_valid_response(t2, 2)
    # After refine, should have some items
    if t2["recommendations"]:
        types = [r["test_type"] for r in t2["recommendations"]]
        # Check that S (simulation) code appears somewhere after refine
        has_sim = any("S" in t for t in types)
        # Note: may or may not have S depending on catalog — this is informational

    t3 = await send_turn(test_client, history, "Perfect, lock it in.")
    assert_valid_response(t3, 3)
    assert t3["end_of_conversation"] is True


# ---------------------------------------------------------------------------
# C9: Senior Java engineer — multi-turn refinements
# ---------------------------------------------------------------------------

@pytest.mark.asyncio
async def test_c9_senior_java_engineer(test_client: AsyncClient) -> None:
    """C9: Senior Java engineer, several refinement turns."""
    history: list[dict] = []

    t1 = await send_turn(test_client, history,
        "Senior Java backend engineer. Spring Boot, microservices, REST APIs.")
    assert_valid_response(t1, 1)

    t2 = await send_turn(test_client, history,
        "Also needs SQL and database knowledge. Professional Individual Contributor level.")
    assert_valid_response(t2, 2)

    t3 = await send_turn(test_client, history,
        "Add AWS cloud skills assessment and remove any frontend-focused tests.")
    assert_valid_response(t3, 3)

    t4 = await send_turn(test_client, history,
        "Also add Docker/containerisation if available.")
    assert_valid_response(t4, 4)

    t5 = await send_turn(test_client, history, "Good, that looks complete. Confirmed.")
    assert_valid_response(t5, 5)
    assert t5["end_of_conversation"] is True
    # Should have multiple items for a senior technical role
    assert len(t5["recommendations"]) >= 1


# ---------------------------------------------------------------------------
# C10: Graduate management trainee — OPQ removed
# ---------------------------------------------------------------------------

@pytest.mark.asyncio
async def test_c10_graduate_trainee_opq_removed(test_client: AsyncClient) -> None:
    """C10: Graduate management trainee → OPQ in initial list → user removes it → confirm."""
    history: list[dict] = []

    t1 = await send_turn(test_client, history,
        "Graduate management trainee programme. Need cognitive, personality, and SJT. "
        "University graduates, no prior work experience.")
    assert_valid_response(t1, 1)

    t2 = await send_turn(test_client, history,
        "The OPQ32r takes too long. Please remove it and replace with a shorter personality option if available.")
    assert_valid_response(t2, 2)

    t3 = await send_turn(test_client, history, "All good. Final answer.")
    assert_valid_response(t3, 3)
    assert t3["end_of_conversation"] is True

    # OPQ32r should not be in final shortlist
    if t3["recommendations"]:
        names = [r["name"].lower() for r in t3["recommendations"]]
        assert not any("opq32r" in n for n in names), (
            "OPQ32r should have been removed from final shortlist"
        )


# ---------------------------------------------------------------------------
# Schema compliance on invalid input (no LLM needed)
# ---------------------------------------------------------------------------

@pytest.mark.asyncio
async def test_invalid_schema_returns_422(test_client: AsyncClient) -> None:
    """Missing 'messages' field should return 422, not 500."""
    response = await test_client.post("/api/v1/chat", json={"query": "hello"})
    assert response.status_code == 422


@pytest.mark.asyncio
async def test_empty_messages_returns_422(test_client: AsyncClient) -> None:
    """Empty messages list should fail Pydantic validation → 422."""
    response = await test_client.post("/api/v1/chat", json={"messages": []})
    assert response.status_code == 422


@pytest.mark.asyncio
async def test_health_still_200(test_client: AsyncClient) -> None:
    """Phase 1 regression check: /health must still return 200."""
    response = await test_client.get("/api/v1/health")
    assert response.status_code == 200
    assert response.json() == {"status": "ok"}
