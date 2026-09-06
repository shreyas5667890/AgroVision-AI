"""
Corrective RAG (CRAG) Package for AgroVision AI.

Exports the CRAG Controller, Relevance Checker, Query Rewriter, and Result models.
"""

from retrieval.crag.corrective_rag import CorrectiveRAGController
from retrieval.crag.models import (
    CRAGCorrection,
    CRAGResult,
    CRAGTraceStep,
    RelevanceAssessment,
)
from retrieval.crag.query_rewriter import QueryRewriter
from retrieval.crag.relevance_checker import RelevanceChecker

__all__ = [
    "CorrectiveRAGController",
    "RelevanceChecker",
    "QueryRewriter",
    "CRAGResult",
    "RelevanceAssessment",
    "CRAGCorrection",
    "CRAGTraceStep",
]
