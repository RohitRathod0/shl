"""
agent/graph.py — LangGraph StateGraph definition, wiring, and singleton management.

This file is the "wiring diagram" of the agent. It imports all nodes and
connects them with edges and conditional routing logic. The compiled graph
is stateless — it is created once at startup and reused across all requests.

Graph topology:
                     ┌──────────────┐
                     │ intent_class │
                     └──────┬───────┘
                            │ (conditional edge)
          ┌─────────────────┼──────────────────────┐
          ▼                 ▼                       ▼
      [clarify]         [retrieve]              [compare]   [refuse]
                            │
                            ▼
                        [recommend]
                            │
          ─────────────────────────────────────
                            ▼
                        [validator]
                            │
                           END

All paths converge at [validator] then END.
end_confirm routes through retrieve → recommend because the LLM needs to see
the shortlist items to repeat them correctly with end_of_conversation=true.
"""

from __future__ import annotations

import time
import structlog
from langgraph.graph import END, StateGraph

from agent.nodes.clarify import clarify_node
from agent.nodes.compare import compare_node
from agent.nodes.intent_classifier import intent_classifier_node
from agent.nodes.recommend import recommend_node
from agent.nodes.refuse import refuse_node
from agent.nodes.retrieve import retrieve_node
from agent.nodes.validator import validator_node
from agent.state import AgentState
from agent.metrics import new_request_metrics

logger = structlog.get_logger(__name__)

# ---------------------------------------------------------------------------
# Module-level singleton
# ---------------------------------------------------------------------------

_compiled_graph = None  # type: ignore[var-annotated]


# ---------------------------------------------------------------------------
# Routing function
# ---------------------------------------------------------------------------


def route_from_intent(state: AgentState) -> str:
    """Conditional router: maps intent → next node name.

    Called by LangGraph after intent_classifier_node runs.
    end_confirm routes through retrieve so the recommend node can see the
    catalog items and output end_of_conversation=true with the correct shortlist.
    """
    intent = state.get("intent", "clarify")

    if intent in ("recommend", "refine", "end_confirm"):
        return "retrieve"
    if intent == "compare":
        return "compare"
    if intent == "refuse":
        return "refuse"
    # clarify or anything unrecognised → clarify (safe default)
    return "clarify"


# ---------------------------------------------------------------------------
# Graph builder
# ---------------------------------------------------------------------------


def build_graph():
    """Build and compile the LangGraph StateGraph.

    Returns:
        Compiled LangGraph graph ready for invocation.
    """
    graph = StateGraph(AgentState)

    # --- Add nodes ---
    graph.add_node("intent_classifier", intent_classifier_node)
    graph.add_node("clarify", clarify_node)
    graph.add_node("retrieve", retrieve_node)
    graph.add_node("recommend", recommend_node)
    graph.add_node("compare", compare_node)
    graph.add_node("refuse", refuse_node)
    graph.add_node("validator", validator_node)

    # --- Entry point ---
    from langgraph.graph import START
    graph.add_edge(START, "intent_classifier")

    # --- Conditional routing from intent_classifier ---
    graph.add_conditional_edges(
        "intent_classifier",
        route_from_intent,
        {
            "retrieve": "retrieve",
            "clarify": "clarify",
            "compare": "compare",
            "refuse": "refuse",
        },
    )

    # --- Fixed edges: all terminal nodes converge at validator ---
    graph.add_edge("retrieve", "recommend")
    graph.add_edge("recommend", "validator")
    graph.add_edge("clarify", "validator")
    graph.add_edge("compare", "validator")
    graph.add_edge("refuse", "validator")
    graph.add_edge("validator", END)

    compiled = graph.compile()
    logger.info("LangGraph agent graph compiled")
    return compiled


# ---------------------------------------------------------------------------
# Singleton helpers
# ---------------------------------------------------------------------------


def initialize_graph() -> None:
    """Build and cache the compiled graph. Call once at app startup."""
    global _compiled_graph  # noqa: PLW0603
    _compiled_graph = build_graph()
    logger.info("Agent graph initialized and cached")


def get_graph():
    """Return the cached compiled graph.

    Raises:
        RuntimeError: If initialize_graph() has not been called.
    """
    if _compiled_graph is None:
        raise RuntimeError(
            "Agent graph not initialized. Call initialize_graph() first "
            "(this happens automatically at app startup via the lifespan handler)."
        )
    return _compiled_graph


# ---------------------------------------------------------------------------
# Public invocation API
# ---------------------------------------------------------------------------


def _extract_current_recommendation_names(messages: list[dict]) -> list[str]:
    """Extract recommendation names from the last assistant message in history.

    When building initial state, we try to recover the shortlist from the
    conversation history so refine/confirm turns work correctly even on
    the first refine after a cold start.
    """
    for msg in reversed(messages):
        if msg.get("role") == "assistant":
            content = msg.get("content", "")
            # Try to parse JSON from assistant message content
            try:
                import json
                parsed = json.loads(content)
                recs = parsed.get("recommendations", [])
                if isinstance(recs, list):
                    return [r.get("name", "") for r in recs if r.get("name")]
            except Exception:  # noqa: BLE001
                pass
    return []


async def run_agent(messages: list[dict]) -> dict:
    """Invoke the compiled graph with the given conversation history.

    Builds the initial AgentState, runs the graph to completion, and returns
    the final state dict.

    Args:
        messages: Full conversation history as [{role, content}, ...].

    Returns:
        Final AgentState dict containing reply, recommendations, end_of_conversation.
    """
    graph = get_graph()

    # Create per-request metrics collector
    metrics = new_request_metrics()

    # Extract shortlist from history so refine/confirm work on subsequent turns
    current_recommendation_names = _extract_current_recommendation_names(messages)

    initial_state: AgentState = {
        "messages": messages,
        "intent": "",
        "filter_criteria_dict": {},
        "retrieved_items_json": [],
        "current_recommendation_names": current_recommendation_names,
        "reply": "",
        "recommendations": [],
        "end_of_conversation": False,
        "validation_error": None,
    }

    logger.info(
        "Running agent graph",
        request_id=metrics.request_id,
        turn_count=len(messages),
        has_shortlist=len(current_recommendation_names) > 0,
    )

    t0 = time.perf_counter()
    final_state = await graph.ainvoke(initial_state)
    latency_ms = round((time.perf_counter() - t0) * 1000, 1)

    rec_count = len(final_state.get("recommendations", []))
    eoc = final_state.get("end_of_conversation", False)

    # Populate any missing top-level metrics fields from final state
    if metrics.intent is None:
        metrics.intent = final_state.get("intent", "unknown")
    metrics.retrieval_count = len(final_state.get("retrieved_items_json", []))

    # Print the structured metrics block
    metrics.finalize(recommendation_count=rec_count, end_of_conversation=eoc)

    return final_state
