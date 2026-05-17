"""
agent/state.py — AgentState TypedDict definition.

This is the single object that flows through every LangGraph node. Every node
receives the full state and returns a dict of ONLY the fields it changes.
LangGraph merges those partial dicts back into the state before calling the
next node.

Why TypedDict and not Pydantic?
  LangGraph's state-merging semantics (nodes return partial dicts) work
  cleanly with TypedDict. Pydantic model instances are not directly compatible
  with the partial-dict update pattern LangGraph uses internally.

Why not dataclass?
  TypedDict provides type-checking at static analysis time without the runtime
  overhead of field validation on every node return.
"""

from typing_extensions import TypedDict


class AgentState(TypedDict):
    """Shared state object passed through all nodes in the LangGraph graph."""

    # ------------------------------------------------------------------
    # Input — set once by run_agent(), never modified by nodes
    # ------------------------------------------------------------------
    messages: list[dict]
    """Full conversation history as [{role, content}, ...] dicts.
    Passed in from the API request payload."""

    # ------------------------------------------------------------------
    # Intent classification result
    # ------------------------------------------------------------------
    intent: str
    """Classified intent of the latest user turn.
    Values: 'clarify' | 'recommend' | 'refine' | 'compare' | 'refuse' | 'end_confirm'
    Set by intent_classifier_node."""

    # ------------------------------------------------------------------
    # Retrieval artifacts
    # ------------------------------------------------------------------
    filter_criteria_dict: dict
    """Serialized FilterCriteria fields extracted from the conversation.
    Stored as dict (not the Pydantic object) because TypedDict requires
    JSON-serializable types. Deserialized back in the retrieve node."""

    retrieved_items_json: list[dict]
    """Serialized list of CatalogItem dicts returned by HybridRetriever.
    Passed as catalog context to the recommend/compare nodes."""

    # ------------------------------------------------------------------
    # Cross-turn shortlist tracking
    # ------------------------------------------------------------------
    current_recommendation_names: list[str]
    """Names of assessments in the CURRENT shortlist.
    Populated at the end of each recommend turn so refine turns know what
    the user already has and can apply deltas rather than starting fresh."""

    # ------------------------------------------------------------------
    # Output — set by terminal nodes (recommend / clarify / compare / refuse)
    # ------------------------------------------------------------------
    reply: str
    """The text response to return to the user."""

    recommendations: list[dict]
    """List of {name, url, test_type} dicts. Empty list when clarifying,
    comparing, or refusing — never null."""

    end_of_conversation: bool
    """True only when the user confirms the shortlist and the task is done."""

    # ------------------------------------------------------------------
    # Validation metadata
    # ------------------------------------------------------------------
    validation_error: str | None
    """Set by validator_node if output fails a validation check.
    Used to log issues without crashing the request."""
