"""
retrieval/embedder.py — Sentence-Transformer wrapper (singleton pattern).

Loading a SentenceTransformer model takes several seconds and significant RAM.
We load it ONCE via get_embedder() and reuse it across every call.

Key design decisions:
  - normalize_embeddings=True → vectors are L2-normalised, so inner product
    in FAISS becomes cosine similarity (values in [-1, 1]).
  - encode_query() is a named method separate from encode_texts() so call
    sites are self-documenting about what they're encoding.
  - dimension property avoids hard-coding 384 in faiss_index.py.
"""

from __future__ import annotations

import numpy as np
import structlog
from sentence_transformers import SentenceTransformer

logger = structlog.get_logger(__name__)

# Module-level singleton — None until first call to get_embedder()
_embedder_instance: Embedder | None = None


class Embedder:
    """Thin wrapper around SentenceTransformer with L2-normalised outputs."""

    def __init__(self, model_name: str) -> None:
        """Load the SentenceTransformer model from HuggingFace hub or local cache."""
        logger.info("Loading sentence-transformer model", model=model_name)
        self._model: SentenceTransformer = SentenceTransformer(model_name)
        logger.info(
            "Model loaded",
            model=model_name,
            dimension=self._model.get_sentence_embedding_dimension(),
        )

    def encode_texts(self, texts: list[str]) -> np.ndarray:
        """Encode a list of strings into L2-normalised float32 vectors.

        Args:
            texts: List of strings to embed.

        Returns:
            numpy array of shape (len(texts), dimension), dtype float32.
        """
        embeddings = self._model.encode(
            texts,
            show_progress_bar=False,
            normalize_embeddings=True,  # cosine-ready
            convert_to_numpy=True,
        )
        return embeddings.astype(np.float32)

    def encode_query(self, query: str) -> np.ndarray:
        """Encode a single query string into a shape-(1, dimension) float32 array.

        Returns a 2-D array so it can be fed directly into faiss.index.search().
        """
        vec = self._model.encode(
            [query],
            show_progress_bar=False,
            normalize_embeddings=True,
            convert_to_numpy=True,
        )
        return vec.astype(np.float32)

    @property
    def dimension(self) -> int:
        """Embedding dimension (384 for all-MiniLM-L6-v2)."""
        return int(self._model.get_sentence_embedding_dimension())


# ---------------------------------------------------------------------------
# Singleton accessor
# ---------------------------------------------------------------------------


def get_embedder(model_name: str = "all-MiniLM-L6-v2") -> Embedder:
    """Return the module-level Embedder singleton, creating it on first call.

    Args:
        model_name: HuggingFace model identifier; only used on first call.

    Returns:
        The shared Embedder instance.
    """
    global _embedder_instance  # noqa: PLW0603
    if _embedder_instance is None:
        _embedder_instance = Embedder(model_name)
    return _embedder_instance
