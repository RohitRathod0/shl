# SHL Assessment Recommender

Conversational SHL assessment recommendation system built with FastAPI, LangGraph, Gemini, and a hybrid retrieval layer based on deterministic filters plus FAISS semantic search.

This repository is the current submission build, not an old Phase 1 snapshot. The `/api/v1/chat` endpoint is live and backed by the full agent flow:

- intent classification
- criteria extraction
- hybrid retrieval
- LLM recommendation / comparison / clarification
- output validation

## Current Architecture

- `app/`: FastAPI app, API routes, config, frontend mounting
- `agent/`: LangGraph nodes, prompts, LLM integration, metrics
- `catalog/`: catalog loading, normalization, embed text construction
- `retrieval/`: FAISS index management, embeddings, deterministic filtering
- `frontend/`: React/Vite UI
- `tests/`: unit, integration, and conversation tests

## Local Run

```bash
pip install -r requirements.txt
uvicorn app.main:app --reload --port 8000
```

Open:

- API health: `http://localhost:8000/api/v1/health`
- Frontend: `http://localhost:8000/app`
- Swagger: `http://localhost:8000/docs`

## Recommended Validation

Offline tests:

```bash
python -m pytest test_schema_offline.py -v --override-ini="testpaths=" --import-mode=importlib
python -m pytest tests/test_rule_based_retrieval.py -v
```

Live harness:

```bash
python -X utf8 harness.py --url http://localhost:8000 --catalog data/shl_product_catalog.json --conversation C1
python -X utf8 harness.py --url http://localhost:8000 --catalog data/shl_product_catalog.json
```

## Notes On Recommendation Counts

The retriever returns a candidate pool, usually up to 20 items. The LLM then selects the final shortlist, usually 1-10 items, from that pool.

So logs like:

- `Retrieval complete count=20`
- `Recommend node complete recommendation_count=3`

mean:

- 20 candidate assessments were retrieved
- 3 were shortlisted as the final response

This is expected behavior, especially when the query is narrow or when no exact technology-specific assessment exists in the catalog.
