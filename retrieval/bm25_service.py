"""
BM25 Service singleton interface for AgroVision AI.

Provides high-level access to the persisted BM25 lexical index.
"""

from __future__ import annotations

from typing import Any

from retrieval.bm25.index import build_bm25_index as _build_bm25_index
from retrieval.bm25.retriever import BM25Retriever
from retrieval.bm25.storage import DEFAULT_BM25_DIR

_bm25_service: BM25Retriever | None = None


def get_bm25_service() -> BM25Retriever:
    """Get or initialize singleton BM25Retriever instance."""
    global _bm25_service
    if _bm25_service is None:
        _bm25_service = BM25Retriever(DEFAULT_BM25_DIR)
        if _bm25_service.is_available:
            try:
                _bm25_service.load_index()
            except Exception:
                pass
    return _bm25_service


def build_bm25_index(force: bool = False) -> dict[str, Any]:
    """Build or rebuild BM25 index from ChromaDB and refresh the service singleton."""
    global _bm25_service
    res = _build_bm25_index(force=force)
    _bm25_service = None  # Reset singleton so next access reloads fresh artifacts
    return res


def bm25_search(
    query: str,
    top_k: int = 4,
    crop: str | None = None,
) -> list[dict[str, Any]]:
    """Execute BM25 keyword search using the singleton retriever."""
    service = get_bm25_service()
    if not service.is_available:
        # Build index on the fly if not yet built
        build_bm25_index()
        service = get_bm25_service()
    return service.search(query=query, top_k=top_k, crop=crop)
