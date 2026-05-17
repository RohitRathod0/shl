"""
agent/nodes/recommend.py - Core LLM reasoning node.

Given retrieved catalog items + full conversation history, calls Gemini to
produce the final reply and 1-10 recommendations. Handles:
  - Fresh recommendations (intent = recommend)
  - Shortlist refinements (intent = refine)
  - End confirmations (intent = end_confirm)

The system prompt encodes all rules so this node stays thin - it just builds
the prompt, calls the LLM, and parses the JSON response.

Catalog context is formatted as a numbered list so the LLM can reference
items by index and the URLs/names are visible for copy-paste into output.
"""

from __future__ import annotations

import asyncio
import structlog
from langchain_core.messages import HumanMessage, SystemMessage
from pydantic import BaseModel, Field
from tenacity import (
    retry,
    retry_if_exception_type,
    stop_after_attempt,
    wait_exponential,
)

from agent.llm import get_llm
from agent.metrics import get_metrics
from agent.prompts.system_prompt import SYSTEM_PROMPT
from agent.state import AgentState
from app.config import get_settings

logger = structlog.get_logger(__name__)

_FALLBACK_REPLY = (
    "I encountered an issue generating recommendations. Please rephrase your request."
)
_MANDATORY_OPQ32R_NAME = "Occupational Personality Questionnaire OPQ32r"
_MANDATORY_OPQ32R_URL = "https://www.shl.com/products/product-catalog/view/occupational-personality-questionnaire-opq32r/"
_SENIOR_LEVELS = {"Executive", "Director", "Manager", "Supervisor", "Front Line Manager"}


class RecommendationPayload(BaseModel):
    """Structured recommendation payload expected from Gemini."""

    name: str = Field(description="Exact assessment name copied from the catalog context.")
    url: str = Field(description="Exact SHL catalog URL copied from the catalog context.")
    test_type: str = Field(description="Comma-joined type codes from the catalog context, for example 'K' or 'P,A'.")


class RecommendationResponsePayload(BaseModel):
    """Structured top-level response expected from Gemini."""

    reply: str = Field(description="Short conversational reply to the user.")
    recommendations: list[RecommendationPayload] = Field(
        description="List of 0 to 10 recommendations from the provided catalog context."
    )
    end_of_conversation: bool = Field(
        description="True only when the user confirms the shortlist is final."
    )


def _preview(text: str, limit: int = 220) -> str:
    """Collapse multi-line text into a short log-safe preview."""
    compact = " ".join(text.split())
    return compact[:limit]


def _should_enforce_opq32r(state: AgentState) -> bool:
    """Return True when the senior-role OPQ32r mandate should be enforced."""
    criteria = state.get("filter_criteria_dict", {}) or {}
    criteria_levels = set(criteria.get("job_levels", []))
    if criteria_levels & _SENIOR_LEVELS:
        return True

    text = " ".join(msg.get("content", "") for msg in state.get("messages", []) if msg.get("role") == "user").lower()
    senior_markers = {
        "executive", "cxo", "director", "director-level", "manager",
        "supervisor", "vp ", "vice president", "c-suite", "senior leadership",
    }
    return any(marker in text for marker in senior_markers)


def _enforce_senior_business_rules(state: AgentState, recommendations: list[dict]) -> list[dict]:
    """Enforce deterministic shortlist rules the LLM is not allowed to violate.

    For senior/managerial roles, OPQ32r is a documented business requirement.
    We only add it if it is present in the retrieved candidate pool.
    """
    if not _should_enforce_opq32r(state):
        return recommendations

    already_present = any(
        rec.get("url") == _MANDATORY_OPQ32R_URL or rec.get("name") == _MANDATORY_OPQ32R_NAME
        for rec in recommendations
    )
    if already_present:
        return recommendations

    candidate = None
    for item in state.get("retrieved_items_json", []):
        if item.get("url") == _MANDATORY_OPQ32R_URL or item.get("name") == _MANDATORY_OPQ32R_NAME:
            candidate = {
                "name": item.get("name", _MANDATORY_OPQ32R_NAME),
                "url": item.get("url", _MANDATORY_OPQ32R_URL),
                "test_type": ",".join(item.get("test_type_codes", [])),
            }
            break

    if candidate is None:
        return recommendations

    logger.info("Enforcing OPQ32r mandate for senior-role shortlist")
    return ([candidate] + recommendations)[:10]


def _faiss_fallback(state: AgentState, reply_prefix: str) -> dict:
    """Return top FAISS-retrieved items directly as recommendations when LLM fails.

    This ensures real SHL catalog data is always shown, even without a working
    Gemini API key. The items are already ranked by semantic similarity from FAISS.

    For end_confirm intent: sets end_of_conversation=True so the conversation
    closes correctly even when the main LLM call fails.
    """
    retrieved_items = state.get("retrieved_items_json", [])
    intent = state.get("intent", "recommend")
    top_items = retrieved_items[:10]

    recommendations = [
        {
            "name": item.get("name", "Unknown Assessment"),
            "url": item.get("url", "https://www.shl.com"),
            "test_type": ",".join(item.get("test_type_codes", [])),
            "description": item.get("description", "")[:150],
        }
        for item in top_items
        if item.get("name") and item.get("url")
    ]

    new_names = [r["name"] for r in recommendations]

    is_confirmation = intent == "end_confirm"
    if is_confirmation:
        reply_prefix = "Here is your confirmed final shortlist of SHL assessments."

    logger.info(
        "FAISS direct fallback used",
        recommendation_count=len(recommendations),
        end_of_conversation=is_confirmation,
    )

    return {
        "reply": reply_prefix,
        "recommendations": recommendations,
        "end_of_conversation": is_confirmation,
        "current_recommendation_names": new_names or state.get("current_recommendation_names", []),
    }


def _format_catalog_context(items: list[dict]) -> str:
    """Format retrieved items as a numbered catalog block for the LLM prompt."""
    if not items:
        return "=== CATALOG CONTEXT ===\n(No items retrieved)\n=== END CATALOG CONTEXT ==="

    lines = ["=== CATALOG CONTEXT (use ONLY these items for recommendations) ==="]
    for i, item in enumerate(items, 1):
        langs = item.get("languages", [])
        lang_str = ", ".join(langs[:5]) + (" +more" if len(langs) > 5 else "")
        desc = item.get("description", "")[:300]
        type_codes = ",".join(item.get("test_type_codes", []))
        type_keys = ", ".join(item.get("test_type_keys", []))

        lines.append(
            f"\n[{i}] NAME: {item['name']}\n"
            f"     URL: {item['url']}\n"
            f"     TYPE_CODES: {type_codes}\n"
            f"     KEYS: {type_keys}\n"
            f"     JOB_LEVELS: {', '.join(item.get('job_levels', []))}\n"
            f"     DURATION: {item.get('duration_raw') or 'Not specified'}\n"
            f"     LANGUAGES: {lang_str or 'Not specified'}\n"
            f"     DESCRIPTION: {desc}"
        )

    lines.append("\n=== END CATALOG CONTEXT ===")
    return "\n".join(lines)


def _format_conversation(messages: list[dict]) -> str:
    """Format full conversation history for the LLM prompt."""
    lines = ["=== CONVERSATION HISTORY ==="]
    for msg in messages:
        role = msg.get("role", "user").capitalize()
        content = msg.get("content", "")
        lines.append(f"{role}: {content}")
    lines.append("=== END CONVERSATION HISTORY ===")
    return "\n".join(lines)


@retry(
    stop=stop_after_attempt(2),
    wait=wait_exponential(multiplier=1, min=2, max=6),
    retry=retry_if_exception_type(Exception),
    reraise=True,
)
def _call_llm(conversation_text: str, catalog_text: str) -> tuple[RecommendationResponsePayload | None, dict, str]:
    """Call Gemini with structured output.

    Returns:
        (parsed_payload_or_none, usage_metadata, raw_preview)
    """
    llm = get_llm()
    human_content = f"{conversation_text}\n\n{catalog_text}"
    structured_llm = llm.with_structured_output(
        RecommendationResponsePayload,
        include_raw=True,
    )

    response = structured_llm.invoke([
        SystemMessage(content=SYSTEM_PROMPT),
        HumanMessage(content=human_content),
    ])

    usage = {}
    raw_message = response.get("raw")
    parsed_payload = response.get("parsed")
    raw_preview = ""

    usage_metadata = getattr(raw_message, "usage_metadata", None) or {}
    response_metadata = getattr(raw_message, "response_metadata", None) or {}
    token_usage = usage_metadata or response_metadata.get("usage_metadata", response_metadata.get("token_usage", {}))
    if token_usage:
        usage = {
            "prompt_tokens": token_usage.get("prompt_token_count", token_usage.get("input_tokens", 0)),
            "completion_tokens": token_usage.get("candidates_token_count", token_usage.get("output_tokens", 0)),
            "total_tokens": token_usage.get("total_token_count", token_usage.get("total_tokens", 0)),
        }

    raw_content = getattr(raw_message, "content", "")
    if isinstance(raw_content, str):
        raw_preview = _preview(raw_content)
    elif raw_content:
        raw_preview = _preview(str(raw_content))

    if isinstance(parsed_payload, RecommendationResponsePayload):
        return parsed_payload, usage, raw_preview

    return None, usage, raw_preview


async def recommend_node(state: AgentState) -> dict:
    """Core LLM recommendation node."""
    messages = state.get("messages", [])
    retrieved_items = state.get("retrieved_items_json", [])
    settings = get_settings()

    conversation_text = _format_conversation(messages)
    catalog_text = _format_catalog_context(retrieved_items)

    logger.info(
        "Recommend node - calling LLM",
        items_in_context=len(retrieved_items),
        intent=state.get("intent"),
    )

    try:
        loop = asyncio.get_event_loop()
        parsed_payload, token_usage, raw_preview = await asyncio.wait_for(
            loop.run_in_executor(None, _call_llm, conversation_text, catalog_text),
            timeout=float(settings.llm_timeout_seconds),
        )
    except asyncio.TimeoutError:
        logger.error("LLM call timed out in recommend_node")
        m = get_metrics()
        if m:
            m.add_fallback("recommend", "LLM timeout - using FAISS direct results")
        return _faiss_fallback(
            state,
            "Request timed out. Showing top results from catalog directly:",
        )
    except Exception as exc:  # noqa: BLE001
        logger.warning(
            "LLM transport failed in recommend_node - using FAISS direct fallback",
            error_type=type(exc).__name__,
            error=str(exc),
            intent=state.get("intent"),
        )
        m = get_metrics()
        if m:
            m.add_fallback(
                "recommend",
                f"{type(exc).__name__}: {str(exc)[:80]} - using FAISS direct results",
            )
        return _faiss_fallback(
            state,
            "Here are the most relevant SHL assessments I found for your role:",
        )

    if token_usage:
        m = get_metrics()
        if m:
            m.add_tokens(
                prompt=token_usage.get("prompt_tokens", 0),
                completion=token_usage.get("completion_tokens", 0),
                total=token_usage.get("total_tokens", 0),
            )
        logger.info(
            "LLM token usage",
            node="recommend",
            prompt_tokens=token_usage.get("prompt_tokens", 0),
            completion_tokens=token_usage.get("completion_tokens", 0),
            total_tokens=token_usage.get("total_tokens", 0),
        )

    if parsed_payload is None:
        logger.warning(
            "LLM structured output parsing failed in recommend_node - using FAISS direct fallback",
            raw_preview=raw_preview,
            intent=state.get("intent"),
        )
        m = get_metrics()
        if m:
            m.add_fallback("recommend", "Structured output parse failure - using FAISS direct results")
        return _faiss_fallback(
            state,
            "Here are the most relevant SHL assessments I found for your role:",
        )

    recommendations = [
        {
            "name": rec.name,
            "url": rec.url,
            "test_type": rec.test_type,
        }
        for rec in parsed_payload.recommendations[:10]
    ]
    recommendations = _enforce_senior_business_rules(state, recommendations)

    parsed = {
        "reply": parsed_payload.reply,
        "recommendations": recommendations,
        "end_of_conversation": parsed_payload.end_of_conversation,
    }

    new_names = [r.get("name", "") for r in parsed["recommendations"] if r.get("name")]

    logger.info(
        "Recommend node complete",
        recommendation_count=len(parsed["recommendations"]),
        end_of_conversation=parsed["end_of_conversation"],
        recommendation_names=[r["name"] for r in parsed["recommendations"]],
    )

    return {
        "reply": parsed["reply"],
        "recommendations": parsed["recommendations"],
        "end_of_conversation": parsed["end_of_conversation"],
        "current_recommendation_names": (
            new_names if new_names else state.get("current_recommendation_names", [])
        ),
    }
