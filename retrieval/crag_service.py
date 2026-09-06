"""
Corrective RAG (CRAG) Service Interface for AgroVision AI.

Provides singleton access to the CorrectiveRAGController and public orchestration
interface for evaluating evidence relevance, performing conditional rewrites,
and returning verified agricultural context.
"""

from __future__ import annotations

import logging
from typing import Any

from config import (
    CRAG_MAX_ATTEMPTS,
    CRAG_RELEVANCE_THRESHOLD,
    RERANKER_CANDIDATE_K,
    RERANKER_FINAL_K,
)
from retrieval.crag.corrective_rag import CorrectiveRAGController
from retrieval.crag.models import CRAGResult

logger = logging.getLogger("AgroVision.Retrieval.CRAGService")

_crag_controller: CorrectiveRAGController | None = None


def get_crag_controller() -> CorrectiveRAGController:
    """Get or initialize singleton CorrectiveRAGController instance."""
    global _crag_controller
    if _crag_controller is None:
        _crag_controller = CorrectiveRAGController(
            max_attempts=CRAG_MAX_ATTEMPTS,
            threshold=CRAG_RELEVANCE_THRESHOLD,
        )
    return _crag_controller


def execute_crag(
    query: dict[str, Any] | str,
    candidate_k: int = RERANKER_CANDIDATE_K,
    final_k: int = RERANKER_FINAL_K,
    crop: str | None = None,
    disease: str | None = None,
    vector_weight: float | None = None,
    bm25_weight: float | None = None,
    graph_weight: float | None = None,
    max_attempts: int | None = None,
    threshold: float | None = None,
) -> CRAGResult:
    """
    Execute Corrective RAG evaluation and bounded re-retrieval pipeline.

    Args:
        query: Query string or context dictionary.
        candidate_k: Number of candidates retrieved from fusion before reranking (default: 20).
        final_k: Number of top reranked evidence items to return (default: 5).
        crop: Optional crop filter override.
        disease: Optional disease filter override.
        vector_weight: Optional ChromaDB fusion weight override.
        bm25_weight: Optional BM25 fusion weight override.
        graph_weight: Optional Neo4j Graph RAG fusion weight override.
        max_attempts: Maximum retry count (default: config.CRAG_MAX_ATTEMPTS).
        threshold: Relevance threshold override (default: config.CRAG_RELEVANCE_THRESHOLD).

    Returns:
        CRAGResult: Comprehensive evaluation, final evidence, and correction trace.
    """
    controller = get_crag_controller()
    return controller.execute(
        query=query,
        candidate_k=candidate_k,
        final_k=final_k,
        crop=crop,
        disease=disease,
        vector_weight=vector_weight,
        bm25_weight=bm25_weight,
        graph_weight=graph_weight,
        max_attempts=max_attempts,
        threshold=threshold,
    )
