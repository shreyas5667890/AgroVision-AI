"""
Corrective RAG (CRAG) Controller for AgroVision AI.

Coordinates the relevance evaluation, conditional query rewriting, and iterative
retrieval loop over the existing hybrid retrieval, fusion, and reranking pipeline.
"""

from __future__ import annotations

import logging
import time
from typing import Any

from config import (
    CRAG_MAX_ATTEMPTS,
    CRAG_RELEVANCE_THRESHOLD,
    RERANKER_CANDIDATE_K,
    RERANKER_FINAL_K,
)
from retrieval.crag.models import CRAGResult, CRAGTraceStep
from retrieval.crag.query_rewriter import QueryRewriter
from retrieval.crag.relevance_checker import RelevanceChecker
from retrieval.query_builder import build_context_aware_query, normalize_crop
from retrieval.reranker_service import rerank_retrieval

logger = logging.getLogger("AgroVision.Retrieval.CRAG.Controller")


class CorrectiveRAGController:
    """
    Orchestrates the Corrective RAG workflow with bounded retries and loop protection.
    """

    def __init__(
        self,
        relevance_checker: RelevanceChecker | None = None,
        query_rewriter: QueryRewriter | None = None,
        max_attempts: int = CRAG_MAX_ATTEMPTS,
        threshold: float = CRAG_RELEVANCE_THRESHOLD,
    ) -> None:
        self.relevance_checker = relevance_checker or RelevanceChecker(threshold=threshold)
        self.query_rewriter = query_rewriter or QueryRewriter()
        self.max_attempts = max_attempts
        self.threshold = threshold

    def execute(
        self,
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
        Execute the complete Corrective RAG pipeline.

        Args:
            query: Agricultural query string or structured context dictionary.
            candidate_k: Number of candidates retrieved from fusion before reranking.
            final_k: Number of top reranked evidence items to return.
            crop: Optional crop filter override.
            disease: Optional disease filter override.
            vector_weight: Optional override for ChromaDB weight.
            bm25_weight: Optional override for BM25 weight.
            graph_weight: Optional override for Neo4j Graph RAG weight.
            max_attempts: Maximum retry count (default: config.CRAG_MAX_ATTEMPTS).
            threshold: Relevance threshold override.

        Returns:
            CRAGResult: Comprehensive evaluation, final evidence, and correction trace.
        """
        start_time = time.time()
        eff_max = max_attempts or self.max_attempts
        eff_thresh = threshold if threshold is not None else self.threshold

        # Extract initial query string and structured context
        context: dict[str, Any] = {}
        if isinstance(query, str):
            original_query_str = query.strip()
            # Try to build initial context bundle
            try:
                bundle = build_context_aware_query({"user_question": original_query_str})
                context = bundle.get("structured_context") or {}
            except Exception as exc:
                logger.debug(f"Initial context inference from query string: {exc}")
        elif isinstance(query, dict):
            context = dict(query)
            original_query_str = (
                query.get("primary_query")
                or query.get("user_question")
                or query.get("question")
                or ""
            ).strip()
            if not original_query_str:
                try:
                    bundle = build_context_aware_query(query)
                    original_query_str = bundle.get("primary_query") or ""
                    context.update(bundle.get("structured_context") or {})
                except Exception as exc:
                    logger.debug(f"Context bundle builder in CRAG: {exc}")
        else:
            original_query_str = str(query)

        # Apply explicit parameter overrides to context
        if crop:
            context["current_crop"] = normalize_crop(crop)
        if disease:
            context["primary_disease"] = str(disease).strip()

        logger.info(
            f"Initiating CRAG: query='{original_query_str[:60]}...', crop='{context.get('current_crop')}', "
            f"disease='{context.get('primary_disease')}', max_attempts={eff_max}, threshold={eff_thresh}"
        )

        attempts = 0
        current_query = original_query_str
        trace: list[dict[str, Any]] = []
        initial_candidates: list[dict[str, Any]] = []
        final_candidates: list[dict[str, Any]] = []
        correction_info: dict[str, Any] = {
            "performed": False,
            "rewritten_query": None,
            "reason": None,
        }
        last_assessment: Any = None

        while attempts < eff_max:
            attempts += 1
            logger.info(f"CRAG Attempt {attempts}/{eff_max}: query='{current_query}'")

            # 1. Execute existing Hybrid Retrieval -> Fusion -> Cross-Encoder Reranking
            try:
                rerank_response = rerank_retrieval(
                    query=current_query,
                    candidate_k=candidate_k,
                    final_k=final_k,
                    crop=context.get("current_crop"),
                    disease=context.get("primary_disease"),
                    vector_weight=vector_weight,
                    bm25_weight=bm25_weight,
                    graph_weight=graph_weight,
                )
            except Exception as exc:
                logger.error(f"Retrieval/Reranking execution failed on attempt {attempts}: {exc}", exc_info=True)
                return CRAGResult(
                    available=False,
                    status="insufficient_evidence",
                    original_query=original_query_str,
                    effective_query=current_query,
                    attempts=attempts,
                    relevance={"score": 0.0, "error": str(exc)},
                    initial_candidates=initial_candidates,
                    final_evidence=[],
                    correction=correction_info,
                    trace=trace,
                    latency_ms=(time.time() - start_time) * 1000,
                    errors={"retrieval": str(exc)},
                )

            # Check if backend completely failed
            if not rerank_response.available and not rerank_response.results:
                logger.warning(f"Reranker unavailable on attempt {attempts}: {rerank_response.errors}")
                return CRAGResult(
                    available=False,
                    status="insufficient_evidence",
                    original_query=original_query_str,
                    effective_query=current_query,
                    attempts=attempts,
                    relevance={"score": 0.0, "error": "All retrieval/reranker backends unavailable"},
                    initial_candidates=initial_candidates,
                    final_evidence=[],
                    correction=correction_info,
                    trace=trace,
                    latency_ms=(time.time() - start_time) * 1000,
                    errors=rerank_response.errors or {"pipeline": "Pipeline unavailable"},
                )

            candidates = rerank_response.results
            final_candidates = candidates
            if attempts == 1:
                initial_candidates = list(candidates)

            # 2. Evaluate evidence relevance using RelevanceChecker
            assessment = self.relevance_checker.evaluate(
                query=current_query,
                candidates=candidates,
                context=context,
                threshold_override=eff_thresh,
            )
            last_assessment = assessment

            # Record step in correction trace
            previews = [
                (c.get("text") or c.get("fact") or "")[:80].replace("\n", " ")
                for c in candidates[:2]
            ]
            action = "accepted" if assessment.relevant else ("rewritten" if attempts < eff_max else "exhausted")
            trace_step = CRAGTraceStep(
                attempt=attempts,
                query=current_query,
                candidate_count=len(candidates),
                relevance_score=assessment.score,
                relevant=assessment.relevant,
                signals=assessment.signals,
                reason=assessment.reason,
                action=action,
                top_evidence_preview=previews,
            )
            trace.append(trace_step.to_dict())

            # 3. Decision Gate: Is evidence sufficient?
            if assessment.relevant:
                status = "sufficient_evidence" if attempts == 1 else "corrected"
                logger.info(
                    f"CRAG decision: {status} (score={assessment.score:.3f} >= threshold={eff_thresh:.3f}) "
                    f"on attempt {attempts}"
                )
                return CRAGResult(
                    available=True,
                    status=status,
                    original_query=original_query_str,
                    effective_query=current_query,
                    attempts=attempts,
                    relevance=assessment.to_dict(),
                    initial_candidates=initial_candidates,
                    final_evidence=candidates,
                    correction=correction_info,
                    trace=trace,
                    latency_ms=(time.time() - start_time) * 1000,
                    errors=rerank_response.errors or {},
                )

            # Evidence insufficient: check if retry limit reached
            if attempts >= eff_max:
                logger.info(
                    f"CRAG retry limit ({eff_max}) reached without meeting threshold. "
                    f"Final score={assessment.score:.3f} < threshold={eff_thresh:.3f}"
                )
                break

            # 4. Generate query rewrite
            rewritten_query, rewrite_reason = self.query_rewriter.rewrite(
                current_query=current_query,
                context=context,
                relevance_reason=assessment.reason,
            )

            # Infinite loop protection: terminate if query cannot be modified
            if rewritten_query.strip().lower() == current_query.strip().lower():
                logger.info(
                    "Rewritten query is identical to current query; terminating CRAG retries "
                    "to prevent redundant retrieval cycle."
                )
                if trace:
                    trace[-1]["action"] = "loop_detected_terminate"
                break

            correction_info = {
                "performed": True,
                "rewritten_query": rewritten_query,
                "reason": rewrite_reason,
            }
            current_query = rewritten_query


        # Fallback when all attempts fail to reach relevance threshold
        latency = (time.time() - start_time) * 1000
        rel_dict = last_assessment.to_dict() if last_assessment else {}
        logger.info(f"CRAG finished with status 'insufficient_evidence' ({attempts} attempts, {latency:.2f}ms)")

        return CRAGResult(
            status="insufficient_evidence",
            original_query=original_query_str,
            effective_query=current_query,
            attempts=attempts,
            relevance=rel_dict,
            initial_candidates=initial_candidates,
            final_evidence=final_candidates,
            correction=correction_info,
            trace=trace,
            latency_ms=latency,
            errors=dict(rerank_response.get("errors", {})) if "rerank_response" in locals() and hasattr(rerank_response, "get") else {},
        )

