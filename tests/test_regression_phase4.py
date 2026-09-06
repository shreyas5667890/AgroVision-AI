"""
Regression Test Suite for Phase 4.

Verifies that adding the Neo4j Knowledge Graph layer caused ZERO regressions:
- ChromaDB collection remains intact with exactly 1,631 chunks.
- ChromaDB semantic retrieval works.
- BM25 index remains intact with exactly 1,631 aligned chunks.
- BM25 keyword retrieval works.
- Context-Aware Query Builder continues working.
"""

from __future__ import annotations

import chromadb
import pytest

from config import VECTOR_DB
from retrieval.bm25_service import bm25_search, get_bm25_service
from retrieval.query_builder import build_context_aware_query, normalize_crop


class TestChromaDBRegression:
    """Verify ChromaDB vector database integrity."""

    def test_chromadb_record_count_is_1631(self):
        client = chromadb.PersistentClient(path=str(VECTOR_DB))
        collection = client.get_collection("agricultural_knowledge")
        count = collection.count()
        assert count == 1631, f"Expected 1,631 records in ChromaDB, but found {count}"

    def test_chromadb_semantic_retrieval(self):
        client = chromadb.PersistentClient(path=str(VECTOR_DB))
        collection = client.get_collection("agricultural_knowledge")
        results = collection.query(
            query_texts=["early blight alternaria solani tomato symptoms"],
            n_results=3,
        )
        assert len(results["ids"][0]) == 3
        top_meta = results["metadatas"][0][0]
        assert "document_id" in top_meta
        assert "source" in top_meta


class TestBM25Regression:
    """Verify BM25 lexical index integrity."""

    def test_bm25_chunk_count_is_1631(self):
        service = get_bm25_service()
        assert service.is_available, "BM25 service should be available"
        count = len(service.corpus_data["chunk_ids"])
        assert count == 1631, f"Expected 1,631 chunks in BM25 index, but found {count}"
        assert service.manifest["total_chunks"] == 1631

    def test_bm25_retrieval(self):
        hits = bm25_search("Alternaria solani tomato early blight", top_k=3, crop="tomato")
        assert len(hits) > 0
        assert any("early blight" in h["text"].lower() or "alternaria" in h["text"].lower() for h in hits)
        assert hits[0]["chunk_id"].startswith("chk_")


class TestQueryBuilderRegression:
    """Verify Context-Aware Query Builder integrity."""

    def test_query_builder_execution(self):
        payload = {
            "current_crop": "Tomato",
            "disease_predictions": [{"disease": "Tomato___Early_blight", "confidence": 0.92}],
            "user_question": "What are the symptoms of early blight?",
        }
        bundle = build_context_aware_query(payload)
        assert bundle["primary_query"]
        assert bundle["structured_context"]["current_crop"].lower() == "tomato"
        assert bundle["intent"] == "disease_symptoms"
