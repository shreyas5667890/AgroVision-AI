#!/usr/bin/env python
"""
AgroVision AI - Knowledge Base Status & Diagnostics CLI.

Displays total indexed documents, chunk counts, ChromaDB record count,
BM25 sync state, Neo4j entity/relationship counts, and system health.

Usage:
    venv\\Scripts\\python kb_status.py
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

# Add project root to sys.path
PROJECT_ROOT = Path(__file__).resolve().parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from ingestion.scanner import scan_knowledge_base
from ingestion.state_manager import IngestionStateManager
from retrieval.bm25_service import get_bm25_service
from retrieval.graph_service import get_graph_importer


def main() -> int:
    print("=========================================")
    print("    AgroVision Knowledge Base Status     ")
    print("=========================================")

    kb_dir = PROJECT_ROOT / "data" / "knowledge_base"
    vector_db_dir = PROJECT_ROOT / "vector_db"
    manifest_path = vector_db_dir / "ingestion_manifest.json"

    # 1. Scanner inspection
    unique_docs, dup_docs = scan_knowledge_base(kb_dir)
    total_discovered = len(unique_docs) + len(dup_docs)

    # 2. Manifest inspection
    state_mgr = IngestionStateManager(manifest_path=manifest_path)
    manifest = state_mgr.manifest_data
    manifest_docs = manifest.get("documents", {})
    last_updated = manifest.get("last_updated") or "Never"

    changes = state_mgr.compute_changes(unique_docs, dup_docs)

    # 3. ChromaDB inspection
    chroma_count = 0
    chroma_status = "UNAVAILABLE"
    try:
        import chromadb
        if vector_db_dir.exists():
            client = chromadb.PersistentClient(path=str(vector_db_dir))
            col = client.get_or_create_collection(name="agricultural_knowledge")
            chroma_count = col.count()
            chroma_status = "HEALTHY"
    except Exception as exc:
        chroma_status = f"ERROR ({exc})"

    # 4. BM25 inspection
    bm25_service = get_bm25_service()
    bm25_chunks = bm25_service.total_chunks if bm25_service.is_available else 0
    bm25_docs = bm25_service.total_documents if bm25_service.is_available else 0
    bm25_status = "HEALTHY" if bm25_service.is_available else "NOT_BUILT"

    # 5. Neo4j inspection
    importer = get_graph_importer()
    neo_health = importer.connection.health_check()
    is_live = neo_health.get("connected", False)
    node_count = neo_health.get("node_count", importer.in_memory_store.node_count)
    rel_count = neo_health.get("relationship_count", importer.in_memory_store.relationship_count)
    neo_status = "LIVE (Neo4j Bolt)" if is_live else "IN-MEMORY FALLBACK"

    print(f"Documents Discovered: {total_discovered} ({len(unique_docs)} unique, {len(dup_docs)} duplicates)")
    print(f"Documents In Manifest: {len(manifest_docs)}")
    print(f"  • New (Unindexed):   {len(changes.new_docs)}")
    print(f"  • Modified:          {len(changes.modified_docs)}")
    print(f"  • Unchanged:         {len(changes.unchanged_docs)}")
    print(f"  • Deleted on disk:   {len(changes.deleted_docs)}")
    print("")
    print("DATABASE METRICS")
    print("----------------")
    print(f"  ChromaDB Chunks:     {chroma_count:,} records [{chroma_status}]")
    print(f"  BM25 Indexed Chunks: {bm25_chunks:,} across {bm25_docs} docs [{bm25_status}]")
    print(f"  Graph Nodes:         {node_count:,} [{neo_status}]")
    print(f"  Graph Relationships: {rel_count:,}")
    print("")
    print(f"Last Ingestion Time:   {last_updated}")

    overall_status = "HEALTHY"
    if changes.has_changes:
        overall_status = "PENDING_SYNC (run ingest_knowledge_base.py)"
    elif chroma_count == 0:
        overall_status = "EMPTY (run ingest_knowledge_base.py)"

    print(f"Overall Status:        {overall_status}")
    print("=========================================")
    return 0


if __name__ == "__main__":
    sys.exit(main())
