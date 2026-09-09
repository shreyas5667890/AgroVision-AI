"""
BM25 lexical index synchronizer for AgroVision AI.
"""

from __future__ import annotations

import logging
from typing import Any

from retrieval.bm25_service import build_bm25_index, get_bm25_service

logger = logging.getLogger("AgroVision.Ingestion.BM25Sync")


class BM25Synchronizer:
    """Synchronizes BM25 lexical index with the latest ChromaDB corpus."""

    def __init__(self, vector_db_path: str = "vector_db") -> None:
        self.vector_db_path = str(vector_db_path)

    def sync(self, force: bool = True) -> dict[str, Any]:
        """
        Rebuild and refresh BM25 lexical index from the current ChromaDB collection.
        Ensures BM25 reflects any new, modified, or deleted document chunks.
        """
        logger.info("Synchronizing BM25 lexical index with ChromaDB at '%s'...", self.vector_db_path)
        try:
            from retrieval.bm25.index import build_bm25_index as _build_index
            from retrieval.bm25.storage import BM25Storage
            from pathlib import Path

            bm25_dir = Path(self.vector_db_path) / "bm25"
            storage = BM25Storage(bm25_dir)

            result = _build_index(
                storage=storage,
                chroma_path=self.vector_db_path,
                force=force,
            )

            chunk_count = result.get("total_chunks", 0)
            manifest = storage.load_manifest() or {}
            doc_count = manifest.get("total_documents", 0)

            logger.info(
                "BM25 synchronized: %d chunks across %d documents (status: %s)",
                chunk_count,
                doc_count,
                result.get("status", "synced"),
            )
            return {
                "success": True,
                "total_chunks": chunk_count,
                "total_documents": doc_count,
                "details": result,
            }
        except Exception as exc:
            logger.error("Failed to synchronize BM25 index: %s", exc)
            return {
                "success": False,
                "error": str(exc),
                "total_chunks": 0,
                "total_documents": 0,
            }
