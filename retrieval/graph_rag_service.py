"""
Graph RAG Service Singleton Interface for AgroVision AI.

Provides high-level access to the Graph RAG retriever for independent
graph-based evidence retrieval alongside ChromaDB and BM25.
"""

from __future__ import annotations

from typing import Any

from retrieval.graph.models import GraphRAGResponse
from retrieval.graph.rag_retriever import GraphRAGRetriever
from retrieval.graph_service import get_graph_importer

_graph_rag_retriever: GraphRAGRetriever | None = None


def get_graph_rag_service() -> GraphRAGRetriever:
    """Get or initialize singleton GraphRAGRetriever instance."""
    global _graph_rag_retriever
    if _graph_rag_retriever is None:
        importer = get_graph_importer()
        _graph_rag_retriever = GraphRAGRetriever(
            connection=importer.connection,
            in_memory_store=importer.in_memory_store,
        )
    return _graph_rag_retriever


def graph_retrieve(
    query: dict[str, Any] | str,
    top_k: int = 10,
) -> GraphRAGResponse:
    """
    Execute Graph RAG retrieval for a structured query or natural question.

    Args:
        query: Context-aware query dictionary or natural question string.
        top_k: Maximum number of normalized graph facts to return (default: 10).

    Returns:
        GraphRAGResponse: Normalized, serializable dictionary containing
                          graph facts with 100% document provenance.
    """
    service = get_graph_rag_service()
    return service.retrieve(query=query, top_k=top_k)
