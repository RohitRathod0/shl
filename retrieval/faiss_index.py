"""
retrieval/faiss_index.py — FAISS index lifecycle: build, save, load, search.

Uses IndexFlatIP (inner-product / dot-product) which, for L2-normalised
vectors, equals cosine similarity.  IndexFlatIP is chosen over IndexIVFFlat
because the catalog only has ~377 items — brute-force is instantaneous and
100% accurate (no quantisation error).

Persistence model:
  Two files are written:
    1. <index_path>       — FAISS binary index (faiss.write_index format)
    2. <meta_path>        — JSON list of entity_ids in the same order as rows
                            in the FAISS index, used to map result indices → items
"""

from __future__ import annotations

import json
import time
from pathlib import Path

import faiss
import numpy as np
import structlog

from catalog.schema import CatalogItem
from retrieval.embedder import Embedder

logger = structlog.get_logger(__name__)


class CatalogFaissIndex:
    """FAISS index over catalog item embeddings with save/load/search helpers."""

    def __init__(self, items: list[CatalogItem], embedder: Embedder) -> None:
        """Initialise with catalog items and an Embedder instance.

        The FAISS index is NOT built yet; call build() explicitly.
        """
        self._items: list[CatalogItem] = items
        self._embedder: Embedder = embedder
        self._index: faiss.IndexFlatIP = faiss.IndexFlatIP(embedder.dimension)

    # ------------------------------------------------------------------
    # Build
    # ------------------------------------------------------------------

    def build(self) -> None:
        """Encode all item embed_texts and add them to the FAISS index.

        After this call the index is ready for search(). build() can be
        called multiple times — it resets the index each time.
        """
        if not self._items:
            logger.warning("build() called with empty item list — index will be empty")
            return

        logger.info("Building FAISS index", num_items=len(self._items))
        t0 = time.perf_counter()

        texts = [item.embed_text for item in self._items]
        vectors: np.ndarray = self._embedder.encode_texts(texts)  # (N, dim) float32

        # Reset and re-add so build() is idempotent
        self._index.reset()
        self._index.add(vectors)

        elapsed = time.perf_counter() - t0
        logger.info(
            "FAISS index built",
            num_vectors=self._index.ntotal,
            elapsed_seconds=round(elapsed, 3),
        )

    # ------------------------------------------------------------------
    # Persistence
    # ------------------------------------------------------------------

    def save(self, index_path: str, meta_path: str) -> None:
        """Write the FAISS binary index and entity-ID metadata to disk.

        Args:
            index_path: Path for the FAISS binary file.
            meta_path:  Path for the JSON metadata file.
        """
        Path(index_path).parent.mkdir(parents=True, exist_ok=True)
        Path(meta_path).parent.mkdir(parents=True, exist_ok=True)

        faiss.write_index(self._index, index_path)

        entity_ids = [item.entity_id for item in self._items]
        with open(meta_path, "w", encoding="utf-8") as fh:
            json.dump({"entity_ids": entity_ids}, fh)

        logger.info(
            "FAISS index saved",
            index_path=index_path,
            meta_path=meta_path,
            vectors=self._index.ntotal,
        )

    @classmethod
    def load(
        cls,
        index_path: str,
        meta_path: str,
        items: list[CatalogItem],
        embedder: Embedder,
    ) -> "CatalogFaissIndex":
        """Load a previously saved FAISS index from disk.

        Reconstructs the _items list in the EXACT same order as the saved
        index rows so that index row i → items[i] mapping is preserved.

        Args:
            index_path: Path to the saved FAISS binary.
            meta_path:  Path to the saved entity-ID JSON.
            items:      Full catalog item list (used for lookup).
            embedder:   Embedder instance (needed for future searches).

        Returns:
            Ready-to-search CatalogFaissIndex instance.

        Raises:
            FileNotFoundError: If either file does not exist.
        """
        logger.info("Loading FAISS index from disk", index_path=index_path)

        faiss_index = faiss.read_index(index_path)

        with open(meta_path, encoding="utf-8") as fh:
            meta = json.load(fh)
        entity_ids: list[str] = meta["entity_ids"]

        # Build a lookup map entity_id → CatalogItem
        id_to_item: dict[str, CatalogItem] = {item.entity_id: item for item in items}

        ordered_items: list[CatalogItem] = []
        for eid in entity_ids:
            item = id_to_item.get(eid)
            if item is None:
                logger.warning("entity_id in index metadata not found in catalog", entity_id=eid)
            else:
                ordered_items.append(item)

        instance = cls.__new__(cls)
        instance._items = ordered_items  # noqa: SLF001
        instance._embedder = embedder  # noqa: SLF001
        instance._index = faiss_index  # noqa: SLF001

        logger.info(
            "FAISS index loaded",
            index_path=index_path,
            vectors=faiss_index.ntotal,
            items=len(ordered_items),
        )
        return instance

    # ------------------------------------------------------------------
    # Search
    # ------------------------------------------------------------------

    def search(self, query_vector: np.ndarray, top_k: int) -> list[CatalogItem]:
        """Search the FAISS index for the top-k nearest neighbours.

        Args:
            query_vector: Shape (1, dimension) float32 array (L2-normalised).
            top_k:        Number of results to return.

        Returns:
            List of CatalogItem ordered by cosine similarity (highest first).
            Empty list if the index is empty or top_k <= 0.
        """
        if self._index.ntotal == 0 or top_k <= 0:
            return []

        # Clamp top_k to available vectors
        effective_k = min(top_k, self._index.ntotal)

        # faiss search returns (distances, indices) — both shape (1, k)
        _distances, indices = self._index.search(query_vector, effective_k)
        flat_indices: list[int] = indices[0].tolist()

        results: list[CatalogItem] = []
        for idx in flat_indices:
            if idx < 0 or idx >= len(self._items):
                continue  # FAISS can return -1 for empty slots
            results.append(self._items[idx])

        return results
