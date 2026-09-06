"""
Unified Retrieval Fusion Service for AgroVision AI.

Orchestrates independent execution of ChromaDB (vector), BM25 (lexical),
and Neo4j (Graph RAG), normalizes their heterogeneous candidates,
and outputs a single ranked candidate pool.
"""

from __future__ import annotations

import logging
import time
from typing import Any

from config import FUSION_BM25_WEIGHT, FUSION_GRAPH_WEIGHT, FUSION_VECTOR_WEIGHT
from llm.rag_service import get_rag_service
from retrieval.bm25_service import get_bm25_service
from retrieval.fusion.fusion import RetrievalFusion
from retrieval.fusion.models import FusedRetrievalResponse
from retrieval.graph_rag_service import graph_retrieve
from retrieval.query_builder import build_context_aware_query, normalize_crop

logger = logging.getLogger("AgroVision.Retrieval.FusionService")

_fusion_engine: RetrievalFusion | None = None


def get_fusion_engine() -> RetrievalFusion:
    """Get or initialize singleton RetrievalFusion instance with configured default weights."""
    global _fusion_engine
    if _fusion_engine is None:
        defaults = {
            "vector": FUSION_VECTOR_WEIGHT,
            "bm25": FUSION_BM25_WEIGHT,
            "graph": FUSION_GRAPH_WEIGHT,
        }
        _fusion_engine = RetrievalFusion(default_weights=defaults)
    return _fusion_engine


def _extract_search_text_and_crop(query: dict[str, Any] | str) -> tuple[str, str | None]:
    """Extract agricultural search query text and canonical crop filter."""
    if isinstance(query, str):
        bundle = build_context_aware_query({"user_question": query})
        crop = bundle["structured_context"].get("current_crop") or bundle["structured_context"].get("recommended_crop")
        return bundle.get("primary_query") or query, crop

    if not isinstance(query, dict):
        return "", None

    # If already a query bundle from build_context_aware_query
    if "primary_query" in query and "structured_context" in query:
        crop = query["structured_context"].get("current_crop") or query["structured_context"].get("recommended_crop")
        return query["primary_query"], normalize_crop(crop)

    # If raw context payload, construct via query builder
    bundle = build_context_aware_query(query)
    crop = bundle["structured_context"].get("current_crop") or bundle["structured_context"].get("recommended_crop")
    return bundle.get("primary_query") or "", normalize_crop(crop)


def fused_retrieve(
    query: dict[str, Any] | str,
    top_k: int = 10,
    vector_weight: float | None = None,
    bm25_weight: float | None = None,
    graph_weight: float | None = None,
    crop: str | None = None,
    disease: str | None = None,
) -> FusedRetrievalResponse:
    """
    Execute unified retrieval across ChromaDB, BM25, and Neo4j Graph RAG.

    Args:
        query: Context-aware query dictionary or natural query text.
        top_k: Maximum number of fused candidates to return (default: 10).
        vector_weight: Optional override for ChromaDB weight.
        bm25_weight: Optional override for BM25 weight.
        graph_weight: Optional override for Neo4j Graph RAG weight.
        crop: Optional explicit crop filter.
        disease: Optional explicit disease filter.

    Returns:
        FusedRetrievalResponse: Normalized, deduplicated, and ranked candidate pool.
    """
    start_time = time.time()
    
    # If explicit crop or disease provided, enrich/wrap query
    if crop or disease:
        if isinstance(query, str):
            query_ctx: dict[str, Any] = {"user_question": query}
            if crop:
                query_ctx["current_crop"] = crop
            if disease:
                query_ctx["predicted_diseases"] = [{"name": disease}]
            query = query_ctx
        elif isinstance(query, dict):
            if crop and "current_crop" not in query and "crop" not in query:
                query["current_crop"] = crop
            if disease and "predicted_diseases" not in query and "disease" not in query:
                query["predicted_diseases"] = [{"name": disease}]

    search_text, extracted_crop = _extract_search_text_and_crop(query)
    effective_crop = crop or extracted_crop

    logger.info(
        f"Fused retrieval initiated: query='{search_text[:60]}...', crop='{effective_crop}', top_k={top_k}"
    )

    vector_results: list[dict[str, Any]] = []
    bm25_results: list[dict[str, Any]] = []
    graph_results: list[dict[str, Any]] = []
    errors: dict[str, str] = {}

    # 1. Independent ChromaDB Retrieval
    try:
        rag_service = get_rag_service()
        if rag_service.available:
            rag_out = rag_service.retrieve(query=search_text, crop=effective_crop, n_results=top_k * 2)
            if rag_out.get("success"):
                vector_results = rag_out.get("chunks", [])
        else:
            errors["vector"] = "ChromaDB vector service unavailable"
    except Exception as exc:
        logger.warning(f"ChromaDB retrieval error: {exc}")
        errors["vector"] = str(exc)

    # 2. Independent BM25 Retrieval
    try:
        bm25_service = get_bm25_service()
        if bm25_service.is_available:
            bm25_results = bm25_service.search(query=search_text, top_k=top_k * 2, crop=effective_crop)
        else:
            errors["bm25"] = "BM25 index unavailable"
    except Exception as exc:
        logger.warning(f"BM25 retrieval error: {exc}")
        errors["bm25"] = str(exc)

    # 3. Independent Neo4j Graph RAG Retrieval
    try:
        graph_out = graph_retrieve(query=query, top_k=top_k * 2)
        if graph_out.get("available"):
            graph_results = graph_out.get("results", [])
        else:
            errors["graph"] = graph_out.get("error") or "Graph RAG unavailable"
    except Exception as exc:
        logger.warning(f"Graph RAG retrieval error: {exc}")
        errors["graph"] = str(exc)

    # 4. Check total availability
    if not vector_results and not bm25_results and not graph_results and len(errors) == 3:
        logger.error("All three retrieval backends failed.")
        return FusedRetrievalResponse(
            available=False,
            results=[],
            weights={},
            metrics={
                "vector_candidates": 0,
                "bm25_candidates": 0,
                "graph_candidates": 0,
                "total_before_dedup": 0,
                "total_after_dedup": 0,
                "fused_returned": 0,
            },
            errors=errors,
            latency_ms=round((time.time() - start_time) * 1000, 2),
        )

    # 5. Resolve custom weights override if provided
    custom_weights: dict[str, float] | None = None
    if vector_weight is not None or bm25_weight is not None or graph_weight is not None:
        custom_weights = {
            "vector": vector_weight if vector_weight is not None else FUSION_VECTOR_WEIGHT,
            "bm25": bm25_weight if bm25_weight is not None else FUSION_BM25_WEIGHT,
            "graph": graph_weight if graph_weight is not None else FUSION_GRAPH_WEIGHT,
        }

    # 6. Execute Fusion Orchestration
    engine = get_fusion_engine()
    fused_candidates, effective_weights, metrics = engine.fuse(
        vector_results=vector_results,
        bm25_results=bm25_results,
        graph_results=graph_results,
        weights=custom_weights,
        top_k=top_k,
    )

    latency = round((time.time() - start_time) * 1000, 2)
    logger.info(
        f"Fusion metrics: Vector candidates: {metrics['vector_candidates']}, "
        f"BM25 candidates: {metrics['bm25_candidates']}, "
        f"Graph candidates: {metrics['graph_candidates']}, "
        f"Candidates before dedup: {metrics['total_before_dedup']}, "
        f"Candidates after dedup: {metrics['total_after_dedup']}, "
        f"Fused candidates: {metrics['fused_returned']} (latency: {latency}ms)"
    )

    return FusedRetrievalResponse(
        available=True,
        results=[c.to_dict() for c in fused_candidates],
        weights=effective_weights,
        metrics=metrics,
        errors=errors,
        latency_ms=latency,
    )
