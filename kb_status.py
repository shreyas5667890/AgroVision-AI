#!/usr/bin/env python
"""
AgroVision AI - Knowledge Base Status & Diagnostics CLI.

Displays total indexed documents, chunk counts, ChromaDB record count,
BM25 sync state, Neo4j entity/relationship counts, per-status document
lists, extraction method distribution, consistency checks, and system health.

Usage:
    venv\\Scripts\\python kb_status.py
"""

from __future__ import annotations

import json
import sys
from collections import Counter
from pathlib import Path

# Add project root to sys.path
PROJECT_ROOT = Path(__file__).resolve().parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from ingestion.scanner import scan_knowledge_base
from ingestion.state_manager import IngestionStateManager
from retrieval.bm25_service import get_bm25_service
from retrieval.graph_service import get_graph_importer


def _doc_label(entry: dict) -> str:
    rel = entry.get("relative_path") or entry.get("source_file") or entry.get("document_id", "?")
    status = entry.get("status", "?")
    chunks = entry.get("chunk_count", "?")
    pages = entry.get("page_count", "?")
    method = entry.get("extraction_method", "")
    method_tag = f" [{method}]" if method else ""
    return f"  - {rel}  (doc_id={entry.get('document_id','?')[:16]}..., pages={pages}, chunks={chunks}){method_tag} [{status}]"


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
    schema_version = manifest.get("schema_version", "v1 (legacy)")
    ingestion_version = manifest.get("ingestion_version", "-")

    changes = state_mgr.compute_changes(unique_docs, dup_docs)

    # Group manifest docs by status
    status_groups: dict[str, list[dict]] = {}
    extraction_methods: Counter = Counter()
    manifest_chunk_total = 0
    manifest_page_total = 0
    failed_docs: list[dict] = []

    for doc_id, entry in manifest_docs.items():
        st = entry.get("status", "unknown")
        status_groups.setdefault(st, []).append(entry)
        if entry.get("extraction_method"):
            extraction_methods[entry["extraction_method"]] += 1
        manifest_chunk_total += int(entry.get("chunk_count") or 0)
        manifest_page_total += int(entry.get("page_count") or 0)
        if st == "failed":
            failed_docs.append(entry)

    # 3. ChromaDB inspection
    chroma_count = 0
    chroma_status = "UNAVAILABLE"
    chroma_distinct_docs: set[str] = set()
    try:
        import chromadb
        if vector_db_dir.exists():
            client = chromadb.PersistentClient(path=str(vector_db_dir))
            col = client.get_or_create_collection(name="agricultural_knowledge")
            chroma_count = col.count()
            chroma_status = "HEALTHY"
            if chroma_count > 0:
                try:
                    peek_count = min(chroma_count, 10000)
                    peek = col.get(limit=peek_count, include=["metadatas"])
                    for m in peek.get("metadatas") or []:
                        if isinstance(m, dict) and m.get("document_id"):
                            chroma_distinct_docs.add(str(m["document_id"]))
                except Exception:
                    pass
    except Exception as exc:
        chroma_status = f"ERROR ({exc})"

    # 4. BM25 inspection
    bm25_service = get_bm25_service()
    bm25_chunks = 0
    bm25_docs = 0
    bm25_status = "NOT_BUILT"
    if bm25_service.is_available:
        try:
            bm25_service._ensure_loaded()
            manifest = getattr(bm25_service, "manifest", None) or {}
            corpus = getattr(bm25_service, "corpus_data", None) or {}
            bm25_chunks = int(manifest.get("total_chunks", 0) or len(corpus.get("chunk_ids", []) or []))
            doc_ids = corpus.get("doc_ids") or []
            bm25_docs = len(set(doc_ids)) if doc_ids else int(manifest.get("total_documents", 0) or 0)
            bm25_status = "HEALTHY"
        except Exception as exc:
            bm25_status = f"ERROR ({exc})"

    # 5. Neo4j inspection
    importer = get_graph_importer()
    neo_health = importer.connection.health_check()
    is_live = neo_health.get("connected", False)
    node_count = neo_health.get("node_count", importer.in_memory_store.node_count)
    rel_count = neo_health.get("relationship_count", importer.in_memory_store.relationship_count)
    neo_backend = "NEO4J BOLT" if is_live else "IN-MEMORY FALLBACK"

    # 6. Consistency checks
    consistency_warnings: list[str] = []
    if manifest_chunk_total > 0 and chroma_count > 0:
        if chroma_count != manifest_chunk_total:
            consistency_warnings.append(
                f"ChromaDB chunk count ({chroma_count}) does NOT match manifest total ({manifest_chunk_total})"
            )
    if bm25_service.is_available and chroma_count > 0:
        if bm25_chunks != chroma_count:
            consistency_warnings.append(
                f"BM25 chunk count ({bm25_chunks}) does NOT match ChromaDB ({chroma_count})"
            )

    # -------- Display --------
    print(f"Manifest Schema:       {schema_version}")
    print(f"Ingestion Version:     {ingestion_version}")
    print(f"Last Ingestion Time:   {last_updated}")
    print("")

    print("DOCUMENT INVENTORY")
    print("------------------")
    print(f"  PDFs on disk:        {total_discovered}  ({len(unique_docs)} unique content + {len(dup_docs)} duplicate content)")
    print(f"  Entries in manifest: {len(manifest_docs)}")
    print(f"  Total pages tracked: {manifest_page_total:,}")
    print(f"  Total chunks tracked:{manifest_chunk_total:,}")
    print("")
    print("  Change set (pending sync):")
    print(f"    - NEW (unindexed):       {len(changes.new_docs)}")
    print(f"    - MODIFIED (changed):    {len(changes.modified_docs)}")
    print(f"    - UNCHANGED:             {len(changes.unchanged_docs)}")
    print(f"    - DELETED on disk:       {len(changes.deleted_docs)}")
    print(f"    - DUPLICATE on disk:     {len(changes.duplicate_docs)}")
    print("")

    print("MANIFEST STATUS BREAKDOWN")
    print("-------------------------")
    for st in sorted(status_groups.keys()):
        docs = status_groups[st]
        print(f"  [{st.upper():10s}] {len(docs):>4} document(s)")
    print("")

    if extraction_methods:
        print("EXTRACTION METHOD DISTRIBUTION")
        print("------------------------------")
        for method, count in extraction_methods.most_common():
            print(f"  {method:20s} {count:>4} document(s)")
        print("")

    if dup_docs:
        print("DUPLICATE PDFs (same SHA-256 content):")
        print("--------------------------------------")
        for sd in dup_docs[:10]:
            print(f"  - {sd.relative_path}")
            print(f"      canonical: {sd.document_id} (hash {sd.sha256_hash[:16]}...)")
        if len(dup_docs) > 10:
            print(f"  ...and {len(dup_docs) - 10} more duplicate file(s)")
        print("")

    if failed_docs:
        print("FAILED DOCUMENTS:")
        print("-----------------")
        for entry in failed_docs:
            err = entry.get("error") or "(no error recorded)"
            print(_doc_label(entry))
            print(f"      Error: {err}")
        print("")

    if changes.new_docs:
        print("NEW (UNINDEXED) DOCUMENTS:")
        print("--------------------------")
        for sd in changes.new_docs:
            print(f"  - {sd.relative_path}  ({sd.document_id}, hash {sd.sha256_hash[:16]}...)")
        print("")

    if changes.modified_docs:
        print("MODIFIED DOCUMENTS (need re-ingestion):")
        print("---------------------------------------")
        for sd in changes.modified_docs:
            print(f"  - {sd.relative_path}  ({sd.document_id}, hash {sd.sha256_hash[:16]}...)")
        print("")

    if changes.deleted_docs:
        print("DELETED DOCUMENTS (on disk removed, need cleanup):")
        print("--------------------------------------------------")
        for entry in changes.deleted_docs:
            did = entry.get("document_id", "?")
            rel = entry.get("relative_path") or entry.get("source_file") or did
            print(f"  - {rel}  ({did})")
        print("")

    print("DATABASE METRICS")
    print("----------------")
    print(f"  ChromaDB:              {chroma_count:,} chunks  [{chroma_status}]")
    if chroma_distinct_docs:
        print(f"    (sampled distinct docs in Chroma: {len(chroma_distinct_docs)})")
    print(f"  BM25 Index:            {bm25_chunks:,} chunks across {bm25_docs} docs  [{bm25_status}]")
    print(f"  Graph Store:           {node_count:,} nodes / {rel_count:,} relationships  [{neo_backend}]")
    print("")

    if consistency_warnings:
        print("[!] CONSISTENCY WARNINGS:")
        print("-------------------------")
        for w in consistency_warnings:
            print(f"    ! {w}")
        print("    -> Run 'venv\\Scripts\\python ingest_knowledge_base.py --force' to rebuild and reconcile.")
        print("")
    else:
        print("[OK] Cross-database chunk counts appear consistent.")
        print("")

    overall_status = "HEALTHY"
    if failed_docs:
        overall_status = "HAS_FAILURES"
    if consistency_warnings:
        overall_status = "INCONSISTENT (needs --force rebuild)"
    if changes.has_changes:
        overall_status = "PENDING_SYNC (run ingest_knowledge_base.py)"
    if chroma_count == 0 and not changes.new_docs and manifest_chunk_total == 0:
        overall_status = "EMPTY (run ingest_knowledge_base.py after adding PDFs)"

    print(f"Overall Status:        {overall_status}")
    print("=========================================")
    return 0


if __name__ == "__main__":
    sys.exit(main())
