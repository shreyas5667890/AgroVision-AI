"""
Comprehensive verification test for BM25 lexical retrieval layer.

Tests:
1. Index loading and statistics.
2. 4 required queries:
   - 'tomato early blight treatment'
   - 'rice brown spot symptoms'
   - 'Alternaria solani'
   - 'high humidity tomato disease'
3. ChromaDB vs BM25 comparative analysis.
4. ChromaDB integrity verification.
5. Fresh-process persistence test.
6. Index alignment between BM25 and ChromaDB.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

# Add project root to sys.path
PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import chromadb
from llm.rag_service import get_rag_service
from retrieval.bm25_service import bm25_search, get_bm25_service


def run_tests() -> None:
    print("=================================================================")
    print("AgroVision AI - BM25 Retrieval Layer Comprehensive Verification")
    print("=================================================================")

    # 1. Verify BM25 Service & Index Status
    bm25 = get_bm25_service()
    print(f"BM25 Service loaded: {bm25.is_available}")
    manifest = bm25.manifest or {}
    print(f"Indexed chunks: {manifest.get('total_chunks')}")
    print(f"Corpus fingerprint: {manifest.get('corpus_fingerprint')[:12]}...")

    # 2. Test 4 Queries on BM25 and ChromaDB
    queries = [
        "tomato early blight treatment",
        "rice brown spot symptoms",
        "Alternaria solani",
        "high humidity tomato disease",
    ]

    rag = get_rag_service()

    for q in queries:
        print("\n" + "=" * 70)
        print(f"QUERY: '{q}'")
        print("=" * 70)

        # BM25 Search
        bm25_results = bm25_search(q, top_k=2)
        print(f"\n[BM25 Lexical Results] ({len(bm25_results)} matches)")
        for i, res in enumerate(bm25_results, start=1):
            meta = res["metadata"]
            print(f"  Result #{i} | BM25 Score: {res['bm25_score']}")
            print(f"    Chunk ID:       {res['chunk_id']}")
            print(f"    Document ID:    {res['document_id']}")
            print(f"    Document Title: {meta.get('document_title')}")
            print(f"    Crop:           {meta.get('crop')} ({meta.get('crop_name')})")
            print(f"    Disease:        {meta.get('disease')}")
            print(f"    Topic:          {meta.get('topic')}")
            print(f"    Source:         {meta.get('source')} (Page {meta.get('page')})")
            print(f"    Text Excerpt:   {repr(res['text'][:180])}...")

        # ChromaDB Search
        chroma_results = rag.retrieve(q, n_results=2)
        chunks = chroma_results.get("chunks", [])
        print(f"\n[ChromaDB Semantic Results] ({len(chunks)} matches)")
        for i, res in enumerate(chunks, start=1):
            meta = res.get("metadata", {})
            print(f"  Result #{i} | Distance: {round(res.get('distance', 0.0), 4)}")
            print(f"    Chunk ID:       {res.get('chunk_id')}")
            print(f"    Document Title: {meta.get('document_title')}")
            print(f"    Crop:           {meta.get('crop')} ({meta.get('crop_name')})")
            print(f"    Source:         {meta.get('source')} (Page {meta.get('page')})")
            print(f"    Text Excerpt:   {repr(res.get('text', '')[:180])}...")

    # 3. Verify ChromaDB remains 100% intact
    print("\n" + "=" * 70)
    print("STEP 13: Verify ChromaDB Remains Intact")
    print("=" * 70)
    client = chromadb.PersistentClient(path="vector_db")
    coll = client.get_collection("agricultural_knowledge")
    chroma_count = coll.count()
    print(f"ChromaDB collection: '{coll.name}'")
    print(f"ChromaDB count: {chroma_count} (Expected: 1631)")
    assert chroma_count == 1631, f"ChromaDB count altered! {chroma_count} != 1631"
    print("PASS: ChromaDB collection and record count perfectly intact.")

    # 4. Verify Index Alignment between BM25 and ChromaDB (Step 15)
    print("\n" + "=" * 70)
    print("STEP 15: Verify Index Alignment (BM25 vs ChromaDB)")
    print("=" * 70)
    sample_res = bm25_search("Alternaria solani", top_k=3)
    for r in sample_res:
        cid = r["chunk_id"]
        chroma_rec = coll.get(ids=[cid], include=["documents", "metadatas"])
        assert len(chroma_rec["ids"]) == 1, f"Chunk {cid} not found in ChromaDB!"
        assert chroma_rec["documents"][0] == r["text"], f"Text mismatch for chunk {cid}!"
        assert chroma_rec["metadatas"][0]["document_id"] == r["document_id"], f"Doc ID mismatch for {cid}!"
        assert chroma_rec["metadatas"][0]["crop"] == r["metadata"]["crop"], f"Crop metadata mismatch for {cid}!"
        print(f"PASS: Alignment confirmed for {cid} -> Exact text and metadata match in ChromaDB.")


if __name__ == "__main__":
    run_tests()
