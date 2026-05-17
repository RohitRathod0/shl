"""
agent/nodes/compare.py — Handles comparison questions.

When the user asks to compare two assessments, this node:
  1. Finds both assessments in the retrieved items (or full catalog as fallback)
  2. Formats side-by-side context from catalog data
  3. Calls LLM with that context and a strict instruction
  4. ALWAYS overrides recommendations to [] — comparisons never modify the shortlist

Why enforce empty recommendations after the LLM call?
  Defense in depth. The system prompt says to set recommendations=[] on
  comparisons, but the LLM might occasionally include items. We enforce
  the rule here regardless of what the LLM returned.
"""

from __future__ import annotations

import asyncio
import json
import structlog
from langchain_core.messages import HumanMessage, SystemMessage
from tenacity import retry, stop_after_attempt, wait_exponential, retry_if_exception_type

from agent.llm import get_llm
from agent.prompts.system_prompt import SYSTEM_PROMPT
from agent.state import AgentState
from app.config import get_settings
from retrieval.retriever import get_retriever

logger = structlog.get_logger(__name__)

_COMPARISON_INSTRUCTION = (
    "Compare the two assessments above using ONLY the information provided in the catalog context. "
    "Do not add information from your training data about these assessments. "
    "Focus on: purpose, target job levels, duration, test type, and key differences. "
    "Respond with ONLY valid JSON (no markdown fences):\n"
    '{"reply": "<your comparison here>", "recommendations": [], "end_of_conversation": false}'
)

_FALLBACK_REPLY = (
    "I was unable to generate a comparison. Could you clarify which two assessments "
    "you'd like me to compare?"
)


def _find_item_by_name(name: str, items: list[dict]) -> dict | None:
    """Find an item in a list of dicts by substring name match (case-insensitive)."""
    name_lower = name.lower()
    for item in items:
        if name_lower in item.get("name", "").lower():
            return item
    return None


def _build_comparison_context(item_a: dict, item_b: dict) -> str:
    """Format two items side-by-side as a comparison context block."""
    def fmt(item: dict, label: str) -> str:
        langs = item.get("languages", [])
        lang_str = ", ".join(langs[:5]) + (" +more" if len(langs) > 5 else "")
        return (
            f"--- {label}: {item['name']} ---\n"
            f"URL: {item['url']}\n"
            f"Type Codes: {','.join(item.get('test_type_codes', []))}\n"
            f"Categories: {', '.join(item.get('test_type_keys', []))}\n"
            f"Job Levels: {', '.join(item.get('job_levels', []))}\n"
            f"Duration: {item.get('duration_raw') or 'Not specified'}\n"
            f"Languages: {lang_str or 'Not specified'}\n"
            f"Remote Testing: {'Yes' if item.get('remote_testing') else 'No'}\n"
            f"Adaptive/IRT: {'Yes' if item.get('adaptive_irt') else 'No'}\n"
            f"Description: {item.get('description', '')[:500]}\n"
        )

    return (
        "=== ASSESSMENT COMPARISON CONTEXT ===\n"
        + fmt(item_a, "Assessment A")
        + "\n"
        + fmt(item_b, "Assessment B")
        + "=== END COMPARISON CONTEXT ==="
    )


def _extract_assessment_names_from_message(message: str, items: list[dict]) -> list[str]:
    """Find assessment names mentioned in the user message using substring matching."""
    message_lower = message.lower()
    found = []
    for item in items:
        item_name = item.get("name", "")
        # Check if any significant word from the item name appears in the message
        words = [w for w in item_name.lower().split() if len(w) > 3]
        if any(w in message_lower for w in words):
            found.append(item_name)
        if len(found) >= 2:
            break
    return found


@retry(
    stop=stop_after_attempt(2),
    wait=wait_exponential(multiplier=1, min=2, max=6),
    retry=retry_if_exception_type(Exception),
    reraise=True,
)
def _call_llm_compare(comparison_ctx: str, conversation: str) -> str:
    """Call LLM for comparison. Returns raw response string."""
    llm = get_llm()
    human_content = (
        f"{conversation}\n\n"
        f"{comparison_ctx}\n\n"
        f"{_COMPARISON_INSTRUCTION}"
    )
    response = llm.invoke([
        SystemMessage(content=SYSTEM_PROMPT),
        HumanMessage(content=human_content),
    ])
    return response.content


async def compare_node(state: AgentState) -> dict:
    """Handle comparison requests.

    Finds the two named assessments, builds a side-by-side context,
    calls LLM, and enforces empty recommendations in the output.

    Returns:
        Dict with reply, empty recommendations, end_of_conversation=False.
    """
    messages = state.get("messages", [])
    retrieved_items = state.get("retrieved_items_json", [])
    settings = get_settings()

    # Get the latest user message to extract assessment names
    latest_user = next(
        (m["content"] for m in reversed(messages) if m.get("role") == "user"), ""
    )

    # First search in retrieved items, then fall back to full catalog
    item_a: dict | None = None
    item_b: dict | None = None

    # Try to identify names from the retrieved context
    mentioned_names = _extract_assessment_names_from_message(latest_user, retrieved_items)

    if len(mentioned_names) >= 2:
        item_a = _find_item_by_name(mentioned_names[0], retrieved_items)
        item_b = _find_item_by_name(mentioned_names[1], retrieved_items)

    # Fallback: search full catalog
    if item_a is None or item_b is None:
        try:
            all_items = get_retriever()._items  # noqa: SLF001
            catalog_dicts = [
                {"name": i.name, "url": i.url, "description": i.description,
                 "test_type_codes": i.test_type_codes, "test_type_keys": i.test_type_keys,
                 "job_levels": i.job_levels, "languages": i.languages,
                 "duration_raw": i.duration_raw, "remote_testing": i.remote_testing,
                 "adaptive_irt": i.adaptive_irt}
                for i in all_items
            ]
            mentioned_names = _extract_assessment_names_from_message(latest_user, catalog_dicts)
            if len(mentioned_names) >= 2:
                item_a = _find_item_by_name(mentioned_names[0], catalog_dicts)
                item_b = _find_item_by_name(mentioned_names[1], catalog_dicts)
        except Exception as exc:  # noqa: BLE001
            logger.warning("Could not access full catalog for comparison", error=str(exc))

    if item_a is None or item_b is None:
        logger.info("Could not identify both assessments for comparison")
        return {
            "reply": (
                "I wasn't able to identify both assessments you'd like to compare. "
                "Could you provide their full names so I can give you an accurate comparison?"
            ),
            "recommendations": [],
            "end_of_conversation": False,
        }

    logger.info("Comparing assessments", a=item_a["name"], b=item_b["name"])

    comparison_ctx = _build_comparison_context(item_a, item_b)
    conversation_text = "\n".join(
        f"{m['role'].capitalize()}: {m['content']}" for m in messages[-6:]
    )

    try:
        loop = asyncio.get_event_loop()
        raw = await asyncio.wait_for(
            loop.run_in_executor(None, _call_llm_compare, comparison_ctx, conversation_text),
            timeout=float(settings.llm_timeout_seconds),
        )
        text = raw.strip()
        if text.startswith("```"):
            lines = text.split("\n")
            text = "\n".join(lines[1:-1]).strip()
        parsed = json.loads(text)
        reply = parsed.get("reply", _FALLBACK_REPLY)
    except Exception as exc:  # noqa: BLE001
        logger.error("Compare LLM call failed", error=str(exc))
        reply = _FALLBACK_REPLY

    # ALWAYS enforce empty recommendations for comparison turns
    return {
        "reply": reply,
        "recommendations": [],  # Hard rule — never modify shortlist on compare
        "end_of_conversation": False,
    }
