"""
retrieval/retriever.py — Hybrid retrieval pipeline entry point.

Pipeline (per query):
  1. apply_filters()     — hard filter (optional, skipped if no criteria)
  2. encode_query()      — embed the query string
  3. FAISS search        — nearest-neighbour lookup in the filtered subset
  4. Return top-k items  — ordered by cosine similarity

This is the ONLY module Phase 2 agent nodes need to call.
The interface (retrieve signature) must remain stable.

Module-level singleton pattern:
  initialize_retriever(settings) → call once at app startup
  get_retriever()                → call anywhere to get the ready instance
"""

from __future__ import annotations

import json
import os
import time
from pathlib import Path

import numpy as np
import structlog

from app.config import Settings
from catalog.loader import load_raw_catalog
from catalog.preprocessor import preprocess_catalog
from catalog.schema import CatalogItem
from retrieval.embedder import Embedder, get_embedder
from retrieval.faiss_index import CatalogFaissIndex
from retrieval.hard_filter import FilterCriteria, apply_filters

logger = structlog.get_logger(__name__)

# ---------------------------------------------------------------------------
# Module-level singleton
# ---------------------------------------------------------------------------

_retriever_instance: HybridRetriever | None = None


def _stored_index_matches_catalog(meta_path: str, items: list[CatalogItem]) -> bool:
    """Return True when saved FAISS metadata matches the current filtered catalog."""
    meta_file = Path(meta_path)
    if not meta_file.exists():
        return False

    try:
        with open(meta_file, encoding="utf-8") as fh:
            meta = json.load(fh)
        stored_ids = meta.get("entity_ids", [])
    except Exception as exc:  # noqa: BLE001
        logger.warning("Could not read FAISS metadata - forcing rebuild", error=str(exc))
        return False

    current_ids = [item.entity_id for item in items]
    return stored_ids == current_ids


# ---------------------------------------------------------------------------
# Core class
# ---------------------------------------------------------------------------


class HybridRetriever:
    """Orchestrates hard filtering + FAISS semantic search into one call."""

    def __init__(
        self,
        items: list[CatalogItem],
        faiss_index: CatalogFaissIndex,
        embedder: Embedder,
        top_k: int = 20,
    ) -> None:
        """Store dependencies; they must already be fully initialised."""
        self._items: list[CatalogItem] = items
        self._index: CatalogFaissIndex = faiss_index
        self._embedder: Embedder = embedder
        self._top_k: int = top_k

    def retrieve(
        self,
        query: str,
        criteria: FilterCriteria | None = None,
    ) -> list[CatalogItem]:
        """Run the full hybrid retrieval pipeline.

        Args:
            query:    Natural-language query string from the user.
            criteria: Optional hard-filter specification.

        Returns:
            Up to top_k CatalogItem objects ordered by semantic relevance.
        """
        t0 = time.perf_counter()

        # Step 1 — Hard filter
        if criteria and criteria.has_any_filter():
            pool = apply_filters(self._items, criteria)
        else:
            pool = self._items

        # Step 2 — Encode query
        query_vec: np.ndarray = self._embedder.encode_query(query)

        # Step 3 — Semantic search
        if len(pool) <= self._top_k:
            # Subset is small enough to return directly after scoring
            results = self._score_subset(query_vec, pool)
        elif pool is self._items:
            # No filtering happened — search the prebuilt global index
            results = self._index.search(query_vec, self._top_k)
        else:
            # Filtering reduced the pool — build a temporary index on the subset
            results = self._search_subset(query_vec, pool)

        elapsed = time.perf_counter() - t0
        logger.debug(
            "retrieve() complete",
            query=query[:60],
            pool_size=len(pool),
            results=len(results),
            elapsed_ms=round(elapsed * 1000, 1),
        )
        return results

    # ------------------------------------------------------------------
    # Private helpers
    # ------------------------------------------------------------------

    def _score_subset(self, query_vec: np.ndarray, pool: list[CatalogItem]) -> list[CatalogItem]:
        """Score a small pool via dot product with query vector.

        Used when pool size < top_k — no point building a full FAISS index.
        """
        import faiss  # local import to keep module loadable without faiss if needed

        if not pool:
            return []

        texts = [item.embed_text for item in pool]
        vecs = self._embedder.encode_texts(texts)  # (N, dim) float32

        # Dot product between query (1, dim) and pool (N, dim) → (1, N)
        scores = (query_vec @ vecs.T).flatten()
        order = scores.argsort()[::-1]  # descending

        return [pool[i] for i in order[: self._top_k]]

    def _search_subset(self, query_vec: np.ndarray, pool: list[CatalogItem]) -> list[CatalogItem]:
        """Build a temporary FAISS index on `pool` and search it.

        For 377 items this takes < 100 ms. Correctness > micro-optimisation.
        """
        import faiss  # noqa: PLC0415

        texts = [item.embed_text for item in pool]
        vecs = self._embedder.encode_texts(texts)

        tmp_index = faiss.IndexFlatIP(self._embedder.dimension)
        tmp_index.add(vecs)

        effective_k = min(self._top_k, tmp_index.ntotal)
        _distances, indices = tmp_index.search(query_vec, effective_k)

        results: list[CatalogItem] = []
        for idx in indices[0].tolist():
            if 0 <= idx < len(pool):
                results.append(pool[idx])
        return results


# ---------------------------------------------------------------------------
# Initialisation helpers
# ---------------------------------------------------------------------------


def initialize_retriever(settings: Settings) -> HybridRetriever:
    """Load the catalog, initialise embedder, build/load FAISS index.

    Called once at application startup. Stores the result in the module-level
    singleton so get_retriever() can return it without reloading anything.

    Args:
        settings: Application settings (from get_settings()).

    Returns:
        Ready HybridRetriever instance.
    """
    global _retriever_instance  # noqa: PLW0603

    logger.info("Initialising retriever", catalog_path=settings.catalog_path)

    # Load and preprocess catalog
    raw = load_raw_catalog(settings.catalog_path)
    items = preprocess_catalog(raw)

    # Load or build the embedding model
    embedder = get_embedder(settings.embedding_model)

    # Decide whether to load a pre-built index or build a fresh one
    index_exists = (
        Path(settings.faiss_index_path).exists()
        and Path(settings.embeddings_path).exists()
    )

    if index_exists and _stored_index_matches_catalog(settings.embeddings_path, items):
        logger.info("Pre-built FAISS index found — loading from disk")
        faiss_index = CatalogFaissIndex.load(
            settings.faiss_index_path,
            settings.embeddings_path,
            items,
            embedder,
        )
    else:
        logger.info("No pre-built index found — building in memory")
        faiss_index = CatalogFaissIndex(items, embedder)
        faiss_index.build()
        # Persist so the next cold start is faster
        try:
            faiss_index.save(settings.faiss_index_path, settings.embeddings_path)
        except OSError as exc:
            logger.warning("Could not save FAISS index to disk", error=str(exc))

    _retriever_instance = HybridRetriever(
        items=items,
        faiss_index=faiss_index,
        embedder=embedder,
        top_k=settings.top_k_semantic,
    )

    logger.info(
        "Retriever ready",
        items=len(items),
        top_k=settings.top_k_semantic,
    )
    return _retriever_instance


def get_retriever() -> HybridRetriever:
    """Return the initialised singleton retriever.

    Raises:
        RuntimeError: If initialize_retriever() has not been called yet.
    """
    if _retriever_instance is None:
        raise RuntimeError(
            "Retriever not initialised. Call initialize_retriever(settings) first "
            "(this happens automatically at app startup via the lifespan handler)."
        )
    return _retriever_instance
