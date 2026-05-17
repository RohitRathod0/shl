import asyncio
from agent.graph import initialize_graph, run_agent
from retrieval.retriever import initialize_retriever
from app.config import get_settings
from catalog.loader import load_raw_catalog
from catalog.preprocessor import preprocess_catalog
from retrieval.embedder import get_embedder
from retrieval.faiss_index import CatalogFaissIndex

async def test_agent():
    settings = get_settings()
    initialize_retriever(settings)
    initialize_graph()
    
    print("\n--- User: I need a test for a Java developer ---")
    messages = [{"role": "user", "content": "I need a test for a Java developer"}]
    
    try:
        final_state = await run_agent(messages)
        print("\n--- Agent Reply ---")
        print(final_state.get("reply", "No reply"))
        print(f"\n--- Recommendations ({len(final_state.get('recommendations', []))}) ---")
        for r in final_state.get("recommendations", []):
            print(f"- {r.get('name')} ({r.get('url')})")
    except Exception as e:
        import traceback
        traceback.print_exc()

asyncio.run(test_agent())
