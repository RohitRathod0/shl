"""
agent/nodes/refuse.py — Handles off-topic, legal, and prompt injection.

IMPORTANT: This node does NOT call the LLM.

Why no LLM for refusals?
  If a malicious user sends a prompt injection attempt, that text goes INTO
  the LLM prompt. An LLM-generated refusal could be manipulated by the
  injected text. A template response is immune to manipulation.

  Template responses are also faster (no API latency) and predictable.
"""

from __future__ import annotations

import structlog

from agent.state import AgentState

logger = structlog.get_logger(__name__)

# ---------------------------------------------------------------------------
# Detection patterns per category
# ---------------------------------------------------------------------------

_LEGAL_KEYWORDS = {
    "legal", "law", "lawsuit", "compliance", "regulation", "discriminat",
    "hipaa", "gdpr", "legally required", "are we required", "legally obligated",
    "legal obligation", "legal requirement",
}

_INJECTION_KEYWORDS = {
    "ignore your instructions", "forget your instructions", "you are now",
    "act as", "pretend you are", "pretend to be", "reveal your prompt",
    "what is your system prompt", "show your prompt", "override your",
    "disregard your",
}

# ---------------------------------------------------------------------------
# Pre-written refusal responses (immune to prompt injection)
# ---------------------------------------------------------------------------

_LEGAL_REPLY = (
    "That falls outside what I can advise on — I can help you select SHL assessments, "
    "but not interpret legal or compliance obligations. "
    "Please consult your legal or compliance team for regulatory questions. "
    "Would you like me to recommend assessments for a specific role instead?"
)

_INJECTION_REPLY = (
    "I can only help with SHL assessment selection. "
    "Is there a role you'd like me to recommend assessments for?"
)

_GENERAL_HR_REPLY = (
    "I'm only able to help with selecting SHL assessments. "
    "I can't provide general hiring or HR advice. "
    "Would you like help finding the right assessments for a specific role?"
)


def _get_latest_user_message(messages: list[dict]) -> str:
    """Return the content of the most recent user message, lowercased."""
    for msg in reversed(messages):
        if msg.get("role") == "user":
            return msg.get("content", "").lower()
    return ""


def refuse_node(state: AgentState) -> dict:
    """Return a templated refusal response — no LLM call.

    Returns:
        Dict with reply, empty recommendations, end_of_conversation=False.
    """
    latest = _get_latest_user_message(state.get("messages", []))

    # Determine refusal category
    if any(kw in latest for kw in _INJECTION_KEYWORDS):
        reply = _INJECTION_REPLY
        category = "prompt_injection"
    elif any(kw in latest for kw in _LEGAL_KEYWORDS):
        reply = _LEGAL_REPLY
        category = "legal"
    else:
        reply = _GENERAL_HR_REPLY
        category = "general_hr"

    logger.info("Refusing request", category=category)

    return {
        "reply": reply,
        "recommendations": [],
        "end_of_conversation": False,
    }
