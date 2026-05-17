"""
tests/conftest.py — Pytest fixtures for the SHL recommender test suite.

Session-scoped fixtures for expensive resources (model loading, index build)
ensure they run once per test session, not once per test.

The test_client fixture uses the real FastAPI app with its full lifespan
(startup = load catalog + build FAISS + compile graph). This is intentional —
tests should reflect real application behavior including startup state.
"""

from typing import AsyncGenerator

import pytest
import pytest_asyncio
from httpx import AsyncClient, ASGITransport

from app.config import get_settings
from catalog.loader import load_raw_catalog
from catalog.preprocessor import preprocess_catalog
from catalog.schema import CatalogItem
from retrieval.embedder import Embedder, get_embedder
from retrieval.faiss_index import CatalogFaissIndex
from retrieval.retriever import HybridRetriever, initialize_retriever

# ---------------------------------------------------------------------------
# Data & Model Fixtures (Session Scope)
# ---------------------------------------------------------------------------


@pytest.fixture(scope="session")
def raw_catalog() -> list[dict]:
    """Load the real raw catalog for tests."""
    settings = get_settings()
    return load_raw_catalog(settings.catalog_path)


@pytest.fixture(scope="session")
def catalog_items(raw_catalog: list[dict]) -> list[CatalogItem]:
    """Preprocess the real catalog into canonical items."""
    return preprocess_catalog(raw_catalog)


@pytest.fixture(scope="session")
def embedder() -> Embedder:
    """Load the sentence transformer model once per test session."""
    settings = get_settings()
    return get_embedder(settings.embedding_model)


@pytest.fixture(scope="session")
def faiss_index(catalog_items: list[CatalogItem], embedder: Embedder) -> CatalogFaissIndex:
    """Build a real FAISS index for tests."""
    index = CatalogFaissIndex(catalog_items, embedder)
    index.build()
    return index


@pytest.fixture(scope="session")
def retriever() -> HybridRetriever:
    """Initialize the full retriever — also sets the module-level singleton
    used by the API and agent nodes (validator_node reads catalog URL set).
    """
    settings = get_settings()
    return initialize_retriever(settings)


# ---------------------------------------------------------------------------
# API Client Fixture (Function scope)
# ---------------------------------------------------------------------------


@pytest_asyncio.fixture
async def test_client(retriever: HybridRetriever) -> AsyncGenerator[AsyncClient, None]:
    """Async HTTP client for testing the FastAPI app.

    Depends on retriever fixture to ensure the retriever singleton is
    initialized before the app's lifespan runs (prevents double init).

    Uses lifespan=True so the app's startup/shutdown hooks fire — this
    compiles the agent graph (Phase 2) inside the test context.
    """
    from app.main import app
    from agent.graph import initialize_graph
    
    # Manually initialize the agent graph since httpx ASGITransport does not automatically trigger lifespan events
    initialize_graph()

    transport = ASGITransport(app=app)
    async with AsyncClient(
        transport=transport,
        base_url="http://testserver",
    ) as client:
        yield client

