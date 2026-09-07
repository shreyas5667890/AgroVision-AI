"""
Cross-Encoder Reranker Service for AgroVision AI.

Orchestrates post-fusion neural reranking:
1. Calls Retrieval Fusion to obtain candidate_k candidates
2. Validates and normalizes candidate representations
3. Jointly scores (query, candidate_text) pairs with CrossEncoder
4. Returns top final_k candidates with preserved provenance
"""

from __future__ import annotations

import logging
import time
from typing import Any

from config import (
    RERANKER_BATCH_SIZE,
    RERANKER_CANDIDATE_K,
    RERANKER_FINAL_K,
)
from retrieval.fusion_service import fused_retrieve
from retrieval.query_builder import build_context_aware_query
from retrieval.reranker.models import RerankedRetrievalResponse
from retrieval.reranker.reranker import CrossEncoderReranker

logger = logging.getLogger("AgroVision.Retrieval.RerankerService")

_reranker_instance: CrossEncoderReranker | None = None


def get_reranker() -> CrossEncoderReranker:
    """Get or initialize singleton CrossEncoderReranker instance."""
    global _reranker_instance
    if _reranker_instance is None:
        _reranker_instance = CrossEncoderReranker()
    return _reranker_instance


def _extract_reranker_query(query: dict[str, Any] | str) -> str:
    """Extract or construct a canonical query string for Cross-Encoder scoring."""
    if isinstance(query, str):
        return query.strip()

    if not isinstance(query, dict):
        return ""

    if "primary_query" in query and query["primary_query"]:
        return str(query["primary_query"]).strip()

    # Build using Context-Aware Query Builder
    try:
        bundle = build_context_aware_query(query)
        return bundle.get("primary_query") or query.get("user_question", "")
    except Exception as exc:
        logger.warning(f"Query builder resolution failed in reranker: {exc}")
        return query.get("user_question", "")


def rerank_candidates(
    query: dict[str, Any] | str,
    candidates: list[dict[str, Any]],
    final_k: int = RERANKER_FINAL_K,
    batch_size: int = RERANKER_BATCH_SIZE,
) -> RerankedRetrievalResponse:
    """
    Rerank an arbitrary candidate pool using the singleton CrossEncoder.

    Args:
        query: Query dictionary or natural string.
        candidates: List of fused candidate dictionaries.
        final_k: Number of top results to return.
        batch_size: Inference batch size.

    Returns:
        RerankedRetrievalResponse: Ranked top evidence with separate reranker scores.
    """
    query_text = _extract_reranker_query(query)
    reranker = get_reranker()
    return reranker.rerank_candidates(
        query=query_text,
        candidates=candidates,
        final_k=final_k,
        batch_size=batch_size,
    )


def rerank_retrieval(
    query: dict[str, Any] | str,
    candidate_k: int = RERANKER_CANDIDATE_K,
    final_k: int = RERANKER_FINAL_K,
    batch_size: int = RERANKER_BATCH_SIZE,
    crop: str | None = None,
    disease: str | None = None,
    vector_weight: float | None = None,
    bm25_weight: float | None = None,
    graph_weight: float | None = None,
) -> RerankedRetrievalResponse:
    """
    Execute full pipeline: Hybrid Retrieval -> Retrieval Fusion -> Cross-Encoder Reranking.

    Args:
        query: Structured context query or query string.
        candidate_k: Pool size retrieved from Fusion (default: 20).
        final_k: Number of reranked candidates to return (default: 5).
        batch_size: Batch size for Cross-Encoder inference.
        crop: Optional crop filter.
        disease: Optional disease filter.
        vector_weight: Optional override for ChromaDB weight.
        bm25_weight: Optional override for BM25 weight.
        graph_weight: Optional override for Neo4j Graph RAG weight.

    Returns:
        RerankedRetrievalResponse: Ranked top evidence.
    """
    start_time = time.time()

    # Parameter validation
    if candidate_k <= 0:
        candidate_k = RERANKER_CANDIDATE_K
    if final_k <= 0:
        final_k = RERANKER_FINAL_K
    if final_k > candidate_k:
        final_k = candidate_k
    if batch_size <= 0:
        batch_size = RERANKER_BATCH_SIZE

    # 1. Execute Retrieval Fusion to obtain candidate_k candidates
    fusion_start = time.time()
    fused_response = fused_retrieve(
        query=query,
        top_k=candidate_k,
        vector_weight=vector_weight,
        bm25_weight=bm25_weight,
        graph_weight=graph_weight,
        crop=crop,
        disease=disease,
    )
    fusion_latency_ms = round((time.time() - fusion_start) * 1000, 2)

    # 2. Check if fusion backend was available or returned results
    if not fused_response.available and not fused_response.results:
        return RerankedRetrievalResponse(
            available=False,
            results=[],
            candidate_k=candidate_k,
            final_k=final_k,
            candidates_received=0,
            candidates_scored=0,
            candidates_skipped=0,
            latency_ms=round((time.time() - start_time) * 1000, 2),
            model=get_reranker().model_name,
            device=str(get_reranker().device or "auto"),
            errors=fused_response.errors or {"fusion": "Retrieval fusion failed"},
        )

    # 3. Rerank the fused candidate pool
    candidates = fused_response.results
    rerank_response = rerank_candidates(
        query=query,
        candidates=candidates,
        final_k=final_k,
        batch_size=batch_size,
    )

    total_latency_ms = round((time.time() - start_time) * 1000, 2)
    rerank_response["latency_ms"] = total_latency_ms
    rerank_response["fusion_latency_ms"] = fusion_latency_ms
    rerank_response["candidate_k"] = candidate_k
    rerank_response["final_k"] = final_k
    if getattr(fused_response, "errors", None):
        rerank_response["errors"] = dict(fused_response.errors)

    logger.info(
        f"Pipeline complete: fusion={fusion_latency_ms}ms, "
        f"total={total_latency_ms}ms, returned={rerank_response.count} candidates"
    )

    return rerank_response

