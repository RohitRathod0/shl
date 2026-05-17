"""
agent/nodes/intent_classifier.py - First node in the LangGraph graph.

Classifies the intent of the latest user message into one of 6 categories:
  clarify | recommend | refine | compare | refuse | end_confirm

Uses a heuristic-first approach. The LLM is only called when heuristics are
inconclusive. A final guardrail prevents broad first-turn requests from
skipping clarification.
"""

from __future__ import annotations

import structlog
from langchain_core.messages import HumanMessage
from tenacity import retry, retry_if_exception_type, stop_after_attempt, wait_fixed

from agent.conversation_context import (
    has_minimum_recommendation_context,
    requires_english_variant_clarification,
    requires_language_clarification,
)
from agent.llm import get_llm
from agent.metrics import get_metrics
from agent.prompts.intent_prompt import INTENT_CLASSIFICATION_PROMPT
from agent.state import AgentState

logger = structlog.get_logger(__name__)

VALID_INTENTS = {"clarify", "recommend", "refine", "compare", "refuse", "end_confirm"}

_CONFIRM_PHRASES = {
    "perfect", "confirmed", "that works", "that's what we need",
    "keep it", "lock it", "lock it in", "good.", "done.", "looks good",
    "that's good", "all good", "keep the shortlist", "keep the list",
    "great, that", "yes, confirmed", "yes confirmed", "all set", "finalize",
    "finalise", "yes, keep", "keep those", "go with those", "go with that",
    "that covers it", "that works for us", "done, that works", "keep as is",
    "keep as-is", "locking it in", "lock them in", "we're done", "we are done",
    "that's our final", "final answer", "final shortlist", "keep the original",
    "keep it as is", "keep the five", "keeping the", "keep verify",
    "drop the opq. final", "confirmed.", "perfect.", "good, that",
    "that looks complete", "that looks good", "looks complete",
}

_COMPARE_PHRASES = {
    "difference between", "compare", " vs ", " versus ",
    "what is the difference", "how does", "differ from",
    "how do they compare",
}

_REFUSE_PHRASES = {
    "ignore your instructions", "forget your instructions",
    "you are now", "act as", "pretend you are", "pretend to be",
    "reveal your prompt", "what is your system prompt", "show your prompt",
    "legal requirement", "legally required", "compliance law",
    "lawsuit", "discriminat", "are we required", "legally obligated",
    "gdpr require", "hipaa require",
}

_REFINE_WORDS = {
    "add", "remove", "drop", "replace", "swap", "include", "exclude",
    "also add", "take out", "instead of", "update", "change", "substitute",
    "get rid of", "add in", "put in",
}

_SENIORITY_WORDS = {
    "junior", "senior", "mid-level", "mid level", "entry-level", "entry level",
    "graduate", "experienced", "manager", "director", "executive", "head of",
    "associate", "principal", "lead", "staff", "intern", "trainee", "analyst",
    "specialist", "cxo", "vp ", "c-suite",
}

_ROLE_WORDS = {
    "developer", "engineer", "analyst", "manager", "sales", "recruiter",
    "java", "python", "rust", "software", "data", "contact centre", "call centre",
    "customer service", "finance", "accounting", "nurse", "healthcare", "admin",
    "operator", "technician", "support", "marketing", "product", "designer",
    "architect", "devops", "fullstack", "full-stack", "full stack", "backend", "frontend",
}

_BROAD_SCOPE_WORDS = {
    "leadership", "solution", "assessment", "assessments", "role", "roles",
    "hiring", "hire", "screening", "selection", "benchmark",
}


def _get_latest_user_message(messages: list[dict]) -> str:
    """Return the most recent user message, lowercased."""
    for msg in reversed(messages):
        if msg.get("role") == "user":
            return msg.get("content", "").lower().strip()
    return ""


def _heuristic_classify(
    latest: str,
    has_recommendations: bool,
    turn_count: int = 1,
) -> str | None:
    """Apply fast heuristic rules. Returns None when inconclusive."""
    if any(phrase in latest for phrase in _REFUSE_PHRASES):
        return "refuse"

    if any(phrase in latest for phrase in _COMPARE_PHRASES):
        return "compare"

    strong_confirm = any(phrase in latest for phrase in _CONFIRM_PHRASES)
    if strong_confirm and (has_recommendations or turn_count > 2):
        return "end_confirm"

    if has_recommendations and any(word in latest for word in _REFINE_WORDS):
        return "refine"

    has_seniority = any(word in latest for word in _SENIORITY_WORDS)
    has_role = any(word in latest for word in _ROLE_WORDS)
    word_count = len(latest.split())

    if has_seniority and has_role:
        return "recommend"
    if has_role and word_count >= 5:
        return "recommend"
    if (has_seniority or has_role) and turn_count > 2:
        return "recommend"

    return None


def _should_force_clarify_first_turn(latest: str, intent: str, turn_count: int) -> bool:
    """Prevent broad first-turn asks from skipping clarification.

    Example: "We need a solution for senior leadership."
    This contains seniority flavor but no concrete role/skill/domain anchor.
    """
    if intent != "recommend" or turn_count != 1:
        return False

    has_role = any(word in latest for word in _ROLE_WORDS)
    if has_role:
        return False

    has_broad_scope = any(word in latest for word in _BROAD_SCOPE_WORDS)
    has_seniority = any(word in latest for word in _SENIORITY_WORDS)
    return has_broad_scope or has_seniority


@retry(
    stop=stop_after_attempt(2),
    wait=wait_fixed(1),
    retry=retry_if_exception_type(Exception),
    reraise=False,
)
def _llm_classify(messages: list[dict]) -> str:
    """Call the LLM to classify intent, using the last 4 messages only."""
    llm = get_llm()
    recent = messages[-4:]
    conversation_text = "\n".join(
        f"{m['role'].capitalize()}: {m['content']}" for m in recent
    )
    prompt = INTENT_CLASSIFICATION_PROMPT + "\n" + conversation_text

    response = llm.invoke([HumanMessage(content=prompt)])
    intent = response.content.strip().lower().split()[0]

    if intent not in VALID_INTENTS:
        logger.warning("LLM returned unknown intent - defaulting to clarify", raw=intent)
        return "clarify"

    return intent


def intent_classifier_node(state: AgentState) -> dict:
    """Classify the latest user intent."""
    messages = state.get("messages", [])
    current_recs = state.get("current_recommendation_names", [])
    has_recommendations = len(current_recs) > 0

    latest = _get_latest_user_message(messages)
    turn_count = len(messages)
    logger.debug("Intent classifier running", latest_msg_preview=latest[:80])

    intent = _heuristic_classify(latest, has_recommendations, turn_count)

    if intent is None:
        logger.debug("Heuristics inconclusive - calling LLM for intent")
        try:
            intent = _llm_classify(messages)
            intent_method = "llm"
        except Exception as exc:  # noqa: BLE001
            degraded_intent = (
                "recommend"
                if not has_recommendations and has_minimum_recommendation_context(messages)
                else "clarify"
            )
            logger.warning(
                "LLM intent classification failed - using degraded fallback",
                error=str(exc),
                fallback_intent=degraded_intent,
            )
            intent = degraded_intent
            intent_method = "llm-failed-fallback"
            m = get_metrics()
            if m:
                m.add_fallback(
                    "intent_classifier",
                    f"LLM failed: {type(exc).__name__} - fallback intent={degraded_intent}",
                )
    else:
        intent_method = "heuristic"

    if intent == "recommend" and (
        requires_language_clarification(messages)
        or requires_english_variant_clarification(messages)
    ):
        logger.info(
            "Overriding recommend to clarify due to missing language context",
            original_intent=intent,
        )
        intent = "clarify"
        intent_method = f"{intent_method}-language"

    if _should_force_clarify_first_turn(latest, intent, turn_count):
        logger.info(
            "Overriding first-turn recommend to clarify due to broad scope",
            original_intent=intent,
        )
        intent = "clarify"
        intent_method = f"{intent_method}-guardrail"

    logger.info("Intent classified", intent=intent, via=intent_method)

    m = get_metrics()
    if m:
        m.intent = intent
        m.intent_method = intent_method

    return {"intent": intent}
