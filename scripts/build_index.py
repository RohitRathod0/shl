"""
scripts/build_index.py — Pre-build the FAISS index to disk.

Run this script as part of your build pipeline or before deploying.
It loads the catalog, embeds all items, builds the FAISS index, and saves
it to disk. When the FastAPI app starts, it will load this pre-built index
instead of rebuilding it from scratch, significantly reducing cold start time.

Usage:
  python -m scripts.build_index
"""

import argparse
import time
from pathlib import Path

import structlog

from app.config import get_settings
from catalog.loader import load_raw_catalog
from catalog.preprocessor import preprocess_catalog
from retrieval.embedder import get_embedder
from retrieval.faiss_index import CatalogFaissIndex

# Configure basic logging for the script
structlog.configure(
    processors=[
        structlog.processors.add_log_level,
        structlog.dev.ConsoleRenderer(),
    ]
)
logger = structlog.get_logger(__name__)


def main() -> None:
    """Execute the index building process."""
    parser = argparse.ArgumentParser(description="Pre-build FAISS index for SHL catalog")
    parser.add_argument(
        "--catalog-path",
        type=str,
        help="Path to raw SHL catalog JSON (overrides .env)",
    )
    parser.add_argument(
        "--output-dir",
        type=str,
        help="Directory to save index files (overrides .env paths)",
    )
    args = parser.parse_args()

    settings = get_settings()
    
    catalog_path = args.catalog_path or settings.catalog_path
    
    if args.output_dir:
        out_dir = Path(args.output_dir)
        index_path = str(out_dir / "faiss.index")
        meta_path = str(out_dir / "embeddings_meta.json")
    else:
        index_path = settings.faiss_index_path
        meta_path = settings.embeddings_path

    logger.info("Starting index build script")
    t0 = time.perf_counter()

    # 1. Load and preprocess
    try:
        raw = load_raw_catalog(catalog_path)
    except ValueError as exc:
        logger.error("Failed to load catalog", error=str(exc))
        return

    items = preprocess_catalog(raw)
    if not items:
        logger.error("No valid items found in catalog. Aborting.")
        return

    # 2. Initialise embedder (downloads model if not cached)
    embedder = get_embedder(settings.embedding_model)

    # 3. Build index
    faiss_index = CatalogFaissIndex(items, embedder)
    faiss_index.build()

    # 4. Save to disk
    faiss_index.save(index_path, meta_path)

    # Summary
    elapsed = time.perf_counter() - t0
    index_size_mb = Path(index_path).stat().st_size / (1024 * 1024)
    
    logger.info(
        "Build complete",
        items_indexed=len(items),
        index_size_mb=round(index_size_mb, 2),
        total_time_seconds=round(elapsed, 2),
    )


if __name__ == "__main__":
    main()
