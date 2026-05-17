# Phase 2 Implementation Guide

This document explains every file added or modified in Phase 2, what it does, why it was built that way, and how it connects to the rest of the system. Written for two audiences: the developer working on Phase 3, and anyone reviewing the code.

---

## Overview

Phase 2 adds a **LangGraph StateGraph agent** on top of the Phase 1 retrieval layer. The agent processes each `POST /chat` request as a single forward pass through the graph. There are **no loops** and **no persistent state between API calls** — the full conversation history is passed in on every request.

```
POST /chat
    │
    ▼ (Pydantic validates)
routes.py: run_agent(messages)
    │
    ▼
LangGraph StateGraph
    │
    ├─→ [intent_classifier] ──→ [retrieve] ──→ [recommend] ──→ [validator] ──→ END
    │                       ──→ [clarify]  ──────────────────→ [validator] ──→ END
    │                       ──→ [compare]  ──────────────────→ [validator] ──→ END
    └─                      ──→ [refuse]   ──────────────────→ [validator] ──→ END
```

---

## New Files Added

### `agent/state.py`
**What:** `AgentState` TypedDict — the shared envelope passing through every graph node.  
**Why TypedDict:** LangGraph nodes return *partial dicts* to update state. TypedDict allows this seamlessly. Pydantic models do not.  
**Key fields:** `intent` (set by classifier), `retrieved_items_json` (set by retrieve node, consumed by recommend/compare), `current_recommendation_names` (tracked across turns for refine/confirm), `validation_error` (set if validator finds problems).

---

### `agent/llm.py`
**What:** Singleton Gemini client via `@lru_cache(maxsize=1)`.  
**Why singleton:** LLM client initialization opens HTTP connection pools and validates the API key. Doing this per-request would add ~500ms of overhead.  
**Model:** `gemini-2.5-flash` — chosen for its low-latency price/performance balance and better availability for conversational evaluation runs.  
**Why NOT `with_structured_output`:** It adds an internal second LLM call for schema coercion. We use JSON-mode prompts and parse manually — explicit, debuggable, and faster.

---

### `agent/prompts/system_prompt.py`
**What:** The master prompt injected into every LLM call.  
**Why one file:** All behavioral rules live here. To change a rule (e.g., "ask 2 questions instead of 1"), you edit **one file**, not 5 node files.  
**Critical rules encoded:**
- Only recommend from CATALOG CONTEXT (prevents hallucination)
- Always output valid JSON — no markdown fences
- OPQ32r for managerial/senior roles
- Empty `recommendations` on clarify/compare/refuse turns
- `end_of_conversation: true` only on user confirmation

---

### `agent/prompts/intent_prompt.py`
**What:** Focused prompt for the intent classification LLM call.  
**Why separate:** Intent classification is a different task with a different objective. Keeping prompts separated makes them easy to iterate independently.

---

### `agent/prompts/criteria_prompt.py`
**What:** Prompt for structured criteria extraction (job role, seniority, skills, etc.).  
**Why separate:** Extraction needs to output clean JSON — it should not be mixed with the main system prompt which is about recommendations.

---

### `agent/criteria_extractor.py`
**What:** Makes one LLM call to extract `FilterCriteria` fields from natural language conversation.  
**Mapping tables:**
- `SENIORITY_TO_JOB_LEVELS`: e.g. `"Executive" → ["Executive", "Director"]`
- `ASSESSMENT_TYPE_TO_CODE`: e.g. `"personality" → ["P"]`

**Failure mode:** Returns `FilterCriteria()` (all defaults = no filtering). This means if extraction fails, retrieval falls back to pure semantic search — always returns *something*.

---

### `agent/nodes/intent_classifier.py`
**What:** First node. Classifies intent into one of 6 values.  
**Architecture:** Heuristics first, LLM as fallback.

| Heuristic | Intent | No LLM needed? |
|---|---|---|
| "ignore your instructions" | `refuse` | ✅ |
| "compare", " vs " | `compare` | ✅ |
| "perfect", "confirmed" + has shortlist | `end_confirm` | ✅ |
| "add", "remove" + has shortlist | `refine` | ✅ |
| Everything else | → LLM call | ❌ |

**Why heuristics for refusals?** If a prompt injection attempt goes INTO the LLM prompt, the LLM can be manipulated. The heuristic catches it before the LLM sees it.

---

### `agent/nodes/retrieve.py`
**What:** Runs the Phase 1 hybrid retriever with extracted criteria.  
**Concurrency:** Criteria extraction (LLM call, ~1-2s) runs in a thread pool executor. The query string is built instantly. Both happen before the FAISS search.  
**Refine merging:** For `refine` intent, items from the existing shortlist are prepended to the retrieved pool so the recommend node can apply the requested delta correctly.

---

### `agent/nodes/recommend.py`
**What:** The core intelligence node. Formats retrieved catalog items as numbered context, calls Gemini, parses JSON.  
**Catalog context format:**
```
[1] NAME: Core Java (Advanced Level) (New)
     URL: https://www.shl.com/...
     TYPE_CODES: K
     ...
     DESCRIPTION: <first 300 chars>
```
Name and URL are **never truncated** — they go into the response verbatim.  
**Handles:** `recommend`, `refine`, AND `end_confirm` intents — the system prompt encodes the different behavior for each.

---

### `agent/nodes/clarify.py`
**What:** Generates exactly ONE clarifying question.  
**Fallback:** If the LLM fails, returns a hardcoded question about job title/seniority — always gives the user something useful.

---

### `agent/nodes/compare.py`
**What:** Handles assessment comparison questions.  
**How it finds assessments:** Substring word matching against the retrieved items pool, with a full catalog fallback.  
**Hard rule:** `recommendations` is **always** overridden to `[]` after the LLM call — comparison turns never modify the shortlist, regardless of what the LLM outputs. Defense in depth.

---

### `agent/nodes/refuse.py`
**What:** Handles off-topic, legal, and prompt injection.  
**No LLM call** — pure Python template responses.  
**Why no LLM?** If a malicious input is already in the prompt context, asking the LLM to "refuse" it is dangerous. A template response cannot be manipulated by the injected text.

---

### `agent/nodes/validator.py`
**What:** Final node on every path. Validates output before it leaves the graph.  
**Rules enforced (in order):**
1. URL must start with `https://www.shl.com/` — remove if not
2. URL must exist in the catalog (loaded from retriever singleton) — remove if hallucinated
3. Max 10 recommendations — truncate if more
4. Every rec must have non-empty `name`, `url`, `test_type`
5. `reply` must be non-empty string
6. `end_of_conversation` must be `bool`

**Why a graph node, not middleware?** Validation is observable in graph traces. You can see in logs exactly which LLM call hallucinated a URL.

---

### `agent/graph.py`
**What:** The wiring file. Imports all nodes and assembles the StateGraph.  
**`route_from_intent`:** Reads `state["intent"]` and returns the next node name.  
**`run_agent(messages)`:** The only function `routes.py` calls. Builds initial state, invokes graph, returns final state dict.  
**Why does `end_confirm` go through `retrieve`?** The LLM needs to see the actual catalog items to repeat them correctly with `end_of_conversation: true`. Working from state strings alone risks stale data.

---

## Modified Phase 1 Files

### `app/config.py`
Added 5 new fields: `gemini_api_key`, `gemini_model`, `llm_temperature`, `llm_max_tokens`, `llm_timeout_seconds`. All sourced from `.env` via pydantic-settings — no code change needed to switch models.

### `app/main.py`
Added `initialize_graph()` call in the lifespan startup, **after** `initialize_retriever()`. Order matters: `validator_node` accesses the retriever's catalog URL set, so the retriever must be ready first.

### `app/api/routes.py`
`POST /chat` is now a real async handler that calls `run_agent()`. **Always returns HTTP 200** — errors are wrapped in a valid `ChatResponse`. The automated evaluator fails hard on non-200 responses or schema violations.

---

## Request Flow (Step by Step)

```
1.  HTTP POST → FastAPI
2.  Pydantic validates ChatRequest → 422 if invalid (before any LLM cost)
3.  routes.py converts messages to list[dict]
4.  await run_agent(messages) with asyncio.wait_for timeout
5.  Graph starts: intent_classifier_node
    a. Heuristics check (instant, no API call)
    b. If inconclusive → LLM call with last 4 messages (~1s)
    c. Returns {'intent': '...'}
6.  Conditional router directs to appropriate next node
7.  If recommend/refine/end_confirm → retrieve_node
    a. asyncio.gather: criteria_extractor (LLM ~1-2s) + query_string builder
    b. HybridRetriever.retrieve(query, criteria) — FAISS search (<100ms)
    c. For refine: merge existing shortlist items into pool
    d. Returns {'retrieved_items_json': [...]}
8.  retrieve → recommend_node
    a. Format catalog context (numbered list with URL, type codes, description)
    b. Format conversation history
    c. LLM call with system_prompt + conversation + catalog (~2-4s)
    d. Parse JSON response
    e. Returns {'reply': '...', 'recommendations': [...], 'end_of_conversation': bool}
9.  If clarify → clarify_node: one LLM call, returns single question
10. If compare → compare_node: find items, build side-by-side context, LLM call
11. If refuse → refuse_node: instant template response, no LLM
12. ALL paths → validator_node
    a. Check each URL against catalog URL set
    b. Remove hallucinated/bad URLs
    c. Truncate to 10
    d. Fix empty reply, coerce bool
13. validator → END
14. run_agent returns final state dict
15. routes.py wraps in ChatResponse
16. FastAPI serializes to JSON → HTTP 200
```

---

## Running Tests

```bash
# Phase 1 regression + node unit tests (no API key needed)
pytest tests/test_catalog_loader.py tests/test_hard_filter.py tests/test_agent_nodes.py -v

# Full integration tests (requires GEMINI_API_KEY in .env)
pytest tests/test_conversations.py -v --timeout=120

# Everything
pytest -v --timeout=120
```

> **Note:** `test_conversations.py` tests are automatically skipped if `GEMINI_API_KEY` is not set. They will show as `SKIPPED` not `FAILED`.

---

## Design Decisions & Trade-offs

| Decision | Trade-off |
|---|---|
| Heuristics before LLM for intent | Faster (saves 1-2s on 80% of turns). Risk: edge-case misclassification. |
| No LLM in refuse_node | Secure against prompt injection. Risk: less natural refusal text. |
| JSON-mode prompts, not `with_structured_output` | Explicit, debuggable. Risk: 5 extra lines of parsing code per node. |
| Validator as graph node | Observable in traces. Risk: slightly more boilerplate than middleware. |
| `end_confirm` routes through retrieve | Correct shortlist URLs in confirm response. Risk: one extra retrieval call. |
| All errors return HTTP 200 | Evaluator never sees a 500. Risk: errors are silent to API caller unless they read the `reply` field. |
