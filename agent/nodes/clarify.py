"""
Generate a single focused clarifying question.

Called when the intent classifier determines the user's request lacks enough
context to make a useful recommendation. Asks exactly one question per turn.

If the LLM call fails, a deterministic fallback question is chosen from the
conversation state so the app still progresses cleanly.
"""

from __future__ import annotations

import json

import structlog
from langchain_core.messages import HumanMessage, SystemMessage
from tenacity import retry, retry_if_exception_type, stop_after_attempt, wait_exponential

from agent.conversation_context import next_clarifying_question
from agent.llm import get_llm
from agent.prompts.system_prompt import SYSTEM_PROMPT
from agent.state import AgentState

logger = structlog.get_logger(__name__)


def _smart_fallback(messages: list[dict]) -> str:
    """Pick the next deterministic clarify question from prior user answers."""
    return next_clarifying_question(messages)


_CLARIFY_INSTRUCTION = """Based on the conversation above, identify the SINGLE most important piece of missing information needed to recommend appropriate SHL assessments.

Ask exactly ONE concise question. Priority order:
  1. Job role / title - if completely absent
  2. Seniority level - if unclear
  3. Key skills or domain - if vague
  4. Language requirements - when the role is multilingual, locale-sensitive, customer-facing, or communication-heavy
  5. English variant - when spoken English roles need a specific variant such as US, UK, or International English

Respond with ONLY valid JSON, no markdown fences:
{"reply": "<your single question here>", "recommendations": [], "end_of_conversation": false}"""


def _format_conversation(messages: list[dict]) -> str:
    """Format the last 4 messages as readable conversation text."""
    recent = messages[-4:]
    return "\n".join(f"{m['role'].capitalize()}: {m['content']}" for m in recent)


@retry(
    stop=stop_after_attempt(2),
    wait=wait_exponential(multiplier=1, min=1, max=4),
    retry=retry_if_exception_type(Exception),
    reraise=False,
)
def _call_llm_for_question(messages: list[dict]) -> str:
    """Call the LLM to generate a clarifying question."""
    llm = get_llm()
    conversation = _format_conversation(messages)
    prompt = f"{conversation}\n\n{_CLARIFY_INSTRUCTION}"

    response = llm.invoke([
        SystemMessage(content=SYSTEM_PROMPT),
        HumanMessage(content=prompt),
    ])

    raw = response.content.strip()
    if raw.startswith("```"):
        lines = raw.split("\n")
        raw = "\n".join(lines[1:-1])

    parsed = json.loads(raw)
    return parsed.get("reply", _smart_fallback(messages))


def clarify_node(state: AgentState) -> dict:
    """Generate a single clarifying question using the LLM or fallback."""
    messages = state.get("messages", [])
    logger.info("Clarify node - asking for more information")

    try:
        question = _call_llm_for_question(messages)
    except Exception as exc:  # noqa: BLE001
        logger.warning("Clarify LLM call failed - using fallback question", error=str(exc))
        question = _smart_fallback(messages)

    return {
        "reply": question,
        "recommendations": [],
        "end_of_conversation": False,
    }
