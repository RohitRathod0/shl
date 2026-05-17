# Codex Fix Log

## Fixed

- Removed the exact assessment-name injection from `agent/nodes/retrieve.py`.
- Replaced it with a generic senior-role supplement based on metadata:
  - senior job levels
  - personality / competency categories
  - leadership / competency / questionnaire language in item text
- Expanded `catalog/preprocessor.py` embed text with category-level natural-language keywords so semantic retrieval has more to work with.
- Added more explicit fallback diagnostics in `agent/nodes/recommend.py`:
  - transport failure vs timeout
  - invalid JSON vs parse failure
  - short raw response preview in logs for parse failures
- Added offline unit tests proving the senior-role supplement is metadata-driven, not exact-name-driven.
- Added a minimal `Dockerfile` and `.dockerignore` so the app can be containerized after live verification.

## Verified Offline

- `python -m pytest tests\test_rule_based_retrieval.py -v`
- `python -m pytest test_schema_offline.py -v --override-ini="testpaths=" --import-mode=importlib`
- `python -m py_compile agent\nodes\retrieve.py agent\nodes\recommend.py catalog\preprocessor.py tests\test_rule_based_retrieval.py`

## Remaining Live Checks

- Rebuild the FAISS index so the new embed text is actually used.
- Restart the FastAPI process so the new `.env` model setting and code changes load into a fresh process.
- Run `C1` again and check:
  - whether the fallback string still appears
  - whether the top-10 now includes the expected senior-role items
  - whether the new logs report transport timeout, invalid JSON, or parse failure
- Run the full harness once `C1` looks healthy.

## Commands To Run Locally

```powershell
Stop-Process -Name python -Force -ErrorAction SilentlyContinue
Remove-Item data\faiss.index, data\embeddings_meta.json -ErrorAction SilentlyContinue
uvicorn app.main:app --reload --port 8000
```

In a second terminal:

```powershell
python -X utf8 harness.py --url http://localhost:8000 --catalog data/shl_product_catalog.json --conversation C1
python -X utf8 harness.py --url http://localhost:8000 --catalog data/shl_product_catalog.json 2>&1 | Tee-Object harness_results.txt
```

## Deployment Prep

```powershell
docker build -t shl-recommender .
docker run --rm -p 8000:8000 --env-file .env shl-recommender
```

## Expected New Log Signals

- `Senior-role retrieval supplement applied`
- `LLM transport failed in recommend_node - using FAISS direct fallback`
- `LLM returned invalid JSON in recommend_node - using FAISS direct fallback`
- `LLM response parsing failed in recommend_node - using FAISS direct fallback`
