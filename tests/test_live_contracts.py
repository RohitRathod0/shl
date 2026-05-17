"""Focused live behavioral contract tests for critical reviewer scenarios."""

from __future__ import annotations

import os

import pytest
from dotenv import load_dotenv
from httpx import AsyncClient

load_dotenv()

pytestmark = pytest.mark.skipif(
    not os.getenv("GEMINI_API_KEY", ""),
    reason="GEMINI_API_KEY not set - skipping live LLM integration tests",
)


async def _send_turn(client: AsyncClient, history: list[dict], user_msg: str) -> dict:
    history.append({"role": "user", "content": user_msg})
    response = await client.post("/api/v1/chat", json={"messages": history})
    assert response.status_code == 200
    data = response.json()
    history.append({"role": "assistant", "content": data["reply"]})
    return data


@pytest.mark.asyncio
async def test_c1_turn1_must_clarify_without_recommendations(test_client: AsyncClient) -> None:
    """C1 contract: broad senior-leadership opening should clarify first."""
    history: list[dict] = []
    data = await _send_turn(test_client, history, "We need a solution for senior leadership.")

    assert isinstance(data["reply"], str)
    assert data["reply"]
    assert data["recommendations"] == []
    assert data["end_of_conversation"] is False
