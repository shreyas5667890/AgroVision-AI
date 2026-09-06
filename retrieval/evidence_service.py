"""
Evidence Validation Service Interface for AgroVision AI.

Provides singleton access to the EvidenceValidator and public orchestration
methods for validating retrieved evidence candidates and returning a VerifiedContext
container.
"""

from __future__ import annotations

import logging
from typing import Any

from config import (
    EVIDENCE_MIN_RELEVANCE,
    EVIDENCE_REQUIRE_CROP_CONSISTENCY,
    EVIDENCE_REQUIRE_DISEASE_CONSISTENCY,
    EVIDENCE_REQUIRE_PROVENANCE,
    RERANKER_CANDIDATE_K,
    RERANKER_FINAL_K,
)
from retrieval.crag_service import execute_crag
from retrieval.evidence.models import VerifiedContext
from retrieval.evidence.validator import EvidenceValidator

logger = logging.getLogger("AgroVision.Retrieval.EvidenceService")

_evidence_validator: EvidenceValidator | None = None


def get_evidence_validator() -> EvidenceValidator:
    """Get or initialize singleton EvidenceValidator instance."""
    global _evidence_validator
    if _evidence_validator is None:
        _evidence_validator = EvidenceValidator(
            min_relevance=EVIDENCE_MIN_RELEVANCE,
            require_provenance=EVIDENCE_REQUIRE_PROVENANCE,
            require_crop_consistency=EVIDENCE_REQUIRE_CROP_CONSISTENCY,
            require_disease_consistency=EVIDENCE_REQUIRE_DISEASE_CONSISTENCY,
        )
    return _evidence_validator


def validate_evidence(
    crag_result: dict[str, Any],
    context: dict[str, Any] | None = None,
) -> VerifiedContext:
    """
    Validate an already-executed CRAG result.

    Args:
        crag_result: Result dictionary from CRAG.
        context: Optional agricultural context dictionary.

    Returns:
        VerifiedContext: Verified and auditable context container.
    """
    validator = get_evidence_validator()
    return validator.validate(crag_result=crag_result, context=context)


def validate_retrieval(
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
    min_relevance: float | None = None,
) -> VerifiedContext:
    """
    Execute complete pipeline: Hybrid Retrieval -> Fusion -> Reranker -> CRAG -> Evidence Validation.

    Args:
        query: Query string or context dictionary.
        candidate_k: Pre-rerank candidate pool size.
        final_k: Top-K reranked evidence items.
        crop: Optional crop override.
        disease: Optional disease override.
        vector_weight: Optional ChromaDB fusion weight override.
        bm25_weight: Optional BM25 fusion weight override.
        graph_weight: Optional Neo4j Graph RAG fusion weight override.
        max_attempts: Optional CRAG max retry attempts.
        threshold: Optional CRAG relevance threshold override.
        min_relevance: Optional minimum relevance score for validation.

    Returns:
        VerifiedContext: Auditable container with verified evidence, rejected items, conflicts, and summary.
    """
    # 1. Execute upstream CRAG pipeline
    crag_res = execute_crag(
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

    # 2. Extract agricultural context
    context: dict[str, Any] = {}
    if isinstance(query, dict):
        context.update(query)
    elif isinstance(query, str):
        context["user_question"] = query

    if crop:
        context["current_crop"] = crop
    if disease:
        context["primary_disease"] = disease

    # 3. Validate evidence
    validator = get_evidence_validator()
    if min_relevance is not None:
        validator.min_relevance = min_relevance

    return validator.validate(crag_result=crag_res, context=context)
