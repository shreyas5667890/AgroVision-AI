"""
Knowledge Graph Service singleton interface for AgroVision AI.

Provides high-level access to the Neo4j agricultural Knowledge Graph and
the independent graph search retrieval interface.
"""

from __future__ import annotations

from typing import Any

from retrieval.graph.connection import Neo4jConnection
from retrieval.graph.importer import GraphImporter
from retrieval.graph.retriever import GraphRetriever

_importer: GraphImporter | None = None
_retriever: GraphRetriever | None = None


def get_graph_importer() -> GraphImporter:
    """Get or initialize singleton GraphImporter instance.

    Only initializes schema constraints/indexes. Population/incremental
    updates are handled exclusively by the ingestion pipeline
    (ingest_knowledge_base.py) to avoid redundant full rescans.
    """
    global _importer
    if _importer is None:
        conn = Neo4jConnection()
        _importer = GraphImporter(connection=conn)
        _importer.init_schema()
    return _importer


def get_graph_retriever() -> GraphRetriever:
    """Get or initialize singleton GraphRetriever instance."""
    global _retriever
    if _retriever is None:
        importer = get_graph_importer()
        _retriever = GraphRetriever(
            connection=importer.connection,
            in_memory_store=importer.in_memory_store,
        )
    return _retriever


def graph_health_check() -> dict[str, Any]:
    """Execute health check against Neo4j knowledge graph."""
    importer = get_graph_importer()
    health = importer.connection.health_check()
    if not health.get("connected"):
        # Augment with in-memory statistics for local observability
        health["in_memory_fallback"] = {
            "node_count": importer.in_memory_store.node_count,
            "relationship_count": importer.in_memory_store.relationship_count,
        }
    return health


def import_graph_data(clear_first: bool = False) -> dict[str, Any]:
    """Import or re-import agricultural facts into Knowledge Graph."""
    global _importer, _retriever
    _importer = GraphImporter(connection=Neo4jConnection())
    stats = _importer.import_graph(clear_first=clear_first)
    _retriever = GraphRetriever(
        connection=_importer.connection,
        in_memory_store=_importer.in_memory_store,
    )
    return stats


def graph_search(
    crop: str | None = None,
    disease: str | None = None,
    limit: int = 10,
) -> dict[str, Any]:
    """Execute independent graph retrieval for crop and disease relationships."""
    retriever = get_graph_retriever()
    return retriever.graph_search(crop=crop, disease=disease, limit=limit)


def graph_retrieve(
    query: dict[str, Any] | str,
    top_k: int = 10,
) -> Any:
    """Execute Graph RAG retrieval for a structured query or natural question."""
    from retrieval.graph_rag_service import graph_retrieve as _graph_retrieve
    return _graph_retrieve(query=query, top_k=top_k)


def get_graph_rag_service() -> Any:
    """Get singleton GraphRAGRetriever instance."""
    from retrieval.graph_rag_service import get_graph_rag_service as _get_graph_rag_service
    return _get_graph_rag_service()

