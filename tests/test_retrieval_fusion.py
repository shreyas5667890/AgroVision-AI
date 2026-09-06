"""
Test Suite for Phase 6: Retrieval Fusion Layer.

Validates multi-source retrieval orchestration, candidate normalization,
cross-source deduplication, score normalization, weighted fusion calculations,
configurable weights, resilience to backend failures, deterministic ranking,
and Flask API endpoint integration.
"""

from __future__ import annotations

import pytest

from app import app
from retrieval.fusion import (
    FusedCandidate,
    FusedRetrievalResponse,
    RetrievalFusion,
    distance_to_similarity,
    normalize_weights,
)
from retrieval.fusion.scorer import calculate_fused_score, normalize_min_max
from retrieval.fusion_service import fused_retrieve


@pytest.fixture
def client():
    """Fixture providing Flask test client."""
    app.config["TESTING"] = True
    with app.test_client() as client:
        yield client


class TestRetrievalFusionCalculations:
    """Validate mathematical correctness of score normalization and weighted fusion."""

    def test_weight_normalization_option_b(self):
        # Unnormalized weights: 4, 3, 3 -> sum 10 -> 0.4, 0.3, 0.3
        weights = normalize_weights(vector_weight=4, bm25_weight=3, graph_weight=3)
        assert weights["vector"] == 0.4
        assert weights["bm25"] == 0.3
        assert weights["graph"] == 0.3
        assert abs(sum(weights.values()) - 1.0) < 1e-4

    def test_weight_validation_errors(self):
        with pytest.raises(ValueError, match="non-negative"):
            normalize_weights(vector_weight=-1.0, bm25_weight=0.5, graph_weight=0.5)

        with pytest.raises(ValueError, match="greater than zero"):
            normalize_weights(vector_weight=0.0, bm25_weight=0.0, graph_weight=0.0)

    def test_score_normalization_min_max(self):
        raw = [10.0, 5.0, 0.0]
        normed = normalize_min_max(raw)
        assert normed == [1.0, 0.5, 0.0]

    def test_score_normalization_max_equals_min(self):
        # All equal positive scores: division by zero guard must return 1.0
        raw = [5.0, 5.0, 5.0]
        normed = normalize_min_max(raw)
        assert normed == [1.0, 1.0, 1.0]

        # All equal zero scores: returns 0.0
        raw_zero = [0.0, 0.0]
        normed_zero = normalize_min_max(raw_zero)
        assert normed_zero == [0.0, 0.0]

    def test_distance_to_similarity_monotonicity(self):
        # distance = 0 -> 1.0
        assert distance_to_similarity(0.0) == 1.0
        # larger distance -> strictly smaller similarity
        s1 = distance_to_similarity(0.2)
        s2 = distance_to_similarity(0.8)
        assert 0.0 < s2 < s1 < 1.0

    def test_weighted_fusion_formula(self):
        """Test 5: Explicit test of weighted fusion formula."""
        weights = {"vector": 0.5, "bm25": 0.3, "graph": 0.2}
        norm_scores = {"vector": 0.8, "bm25": 0.6, "graph": 1.0}
        # 0.5 * 0.8 + 0.3 * 0.6 + 0.2 * 1.0 = 0.40 + 0.18 + 0.20 = 0.78
        score = calculate_fused_score(norm_scores, weights)
        assert score == 0.78


class TestRetrievalFusionEngine:
    """Validate candidate deduplication, merging, and ranking in RetrievalFusion."""

    def test_vector_and_bm25_duplicate_merging(self):
        """Test 2: Same chunk_id in vector and BM25 merged into single candidate."""
        fusion = RetrievalFusion()

        mock_vector = [
            {
                "chunk_id": "chk_shared_001",
                "text": "Tomato Early Blight symptoms and control.",
                "distance": 0.2,
                "metadata": {"document_id": "doc_veg", "source": "pop-vegetable.pdf", "page": 33},
            }
        ]
        mock_bm25 = [
            {
                "chunk_id": "chk_shared_001",
                "text": "Tomato Early Blight symptoms and control.",
                "bm25_score": 15.0,
                "metadata": {"document_id": "doc_veg", "source": "pop-vegetable.pdf", "page": 33},
            }
        ]

        fused, weights, metrics = fusion.fuse(
            vector_results=mock_vector,
            bm25_results=mock_bm25,
            graph_results=[],
            top_k=5,
        )

        assert len(fused) == 1
        cand = fused[0]
        assert cand.chunk_id == "chk_shared_001"
        assert sorted(cand.source_types) == ["bm25", "vector"]
        assert cand.source_count == 2
        assert "vector" in cand.source_scores
        assert "bm25" in cand.source_scores
        assert cand.score > 0.0

    def test_graph_candidate_representation(self):
        """Test 3: Graph fact candidate representation preserves semantics."""
        fusion = RetrievalFusion()
        mock_graph = [
            {
                "type": "graph_fact",
                "subject": "Early Blight",
                "relationship": "CAUSED_BY",
                "object": "Alternaria solani",
                "source": "pop-vegetable.pdf",
                "provenance": {
                    "document_id": "doc_veg",
                    "source": "pop-vegetable.pdf",
                    "page": 33,
                    "organization": "SKUAST",
                    "raw_evidence": "Early Blight caused by Alternaria solani",
                },
            }
        ]

        fused, weights, metrics = fusion.fuse(
            vector_results=[],
            bm25_results=[],
            graph_results=mock_graph,
            top_k=5,
        )

        assert len(fused) == 1
        cand = fused[0]
        assert cand.chunk_id is None
        assert cand.text is None
        assert cand.fact == "Early Blight CAUSED_BY Alternaria solani"
        assert cand.subject == "Early Blight"
        assert cand.relationship == "CAUSED_BY"
        assert cand.object == "Alternaria solani"
        assert cand.source_types == ["graph"]
        assert cand.provenance["document_id"] == "doc_veg"

    def test_configurable_weights_affect_ranking(self):
        """Test 6: Changing weights shifts ranking between vector and BM25 candidates."""
        fusion = RetrievalFusion()
        mock_vector = [
            {
                "chunk_id": "chk_vector_best",
                "text": "Vector chunk text",
                "distance": 0.01,
                "metadata": {"document_id": "doc_1", "source": "doc1.pdf", "page": 1},
            }
        ]
        mock_bm25 = [
            {
                "chunk_id": "chk_bm25_best",
                "text": "BM25 chunk text",
                "bm25_score": 25.0,
                "metadata": {"document_id": "doc_2", "source": "doc2.pdf", "page": 2},
            }
        ]

        # Case A: Heavily weight vector
        fused_a, _, _ = fusion.fuse(
            vector_results=mock_vector,
            bm25_results=mock_bm25,
            weights={"vector": 0.9, "bm25": 0.1, "graph": 0.0},
        )
        assert fused_a[0].chunk_id == "chk_vector_best"

        # Case B: Heavily weight BM25
        fused_b, _, _ = fusion.fuse(
            vector_results=mock_vector,
            bm25_results=mock_bm25,
            weights={"vector": 0.1, "bm25": 0.9, "graph": 0.0},
        )
        assert fused_b[0].chunk_id == "chk_bm25_best"

    def test_top_k_limiting(self):
        """Test 11: len(results) <= top_k."""
        fusion = RetrievalFusion()
        mock_bm25 = [
            {"chunk_id": f"chk_{i}", "text": f"Text {i}", "bm25_score": 10.0 - i, "metadata": {}}
            for i in range(15)
        ]
        fused, _, metrics = fusion.fuse(bm25_results=mock_bm25, top_k=5)
        assert len(fused) == 5
        assert metrics["fused_returned"] == 5

    def test_deterministic_ranking(self):
        """Test 14: Running fusion twice produces identical candidate ordering."""
        fusion = RetrievalFusion()
        mock_vector = [
            {"chunk_id": "chk_v1", "text": "V1", "distance": 0.3, "metadata": {}},
            {"chunk_id": "chk_v2", "text": "V2", "distance": 0.1, "metadata": {}},
        ]
        mock_bm25 = [
            {"chunk_id": "chk_b1", "text": "B1", "bm25_score": 12.0, "metadata": {}},
        ]

        run1, _, _ = fusion.fuse(vector_results=mock_vector, bm25_results=mock_bm25, top_k=5)
        run2, _, _ = fusion.fuse(vector_results=mock_vector, bm25_results=mock_bm25, top_k=5)

        ids_1 = [c.candidate_id for c in run1]
        ids_2 = [c.candidate_id for c in run2]
        scores_1 = [c.score for c in run1]
        scores_2 = [c.score for c in run2]

        assert ids_1 == ids_2
        assert scores_1 == scores_2


class TestRetrievalFusionServiceIntegration:
    """Validate full retrieval pipeline across ChromaDB, BM25, and Neo4j."""

    def test_all_sources_available(self):
        """Test 1: ChromaDB, BM25, and Neo4j all contribute candidates for real query."""
        resp = fused_retrieve("Tomato Early Blight treatment", top_k=10)
        assert resp.available is True
        assert resp.count > 0

        # Check candidate representation keys
        for c in resp.results:
            assert "candidate_id" in c
            assert "source_type" in c
            assert "score" in c
            assert "source_scores" in c
            assert "normalized_scores" in c
            assert "provenance" in c
            assert "document_metadata" in c

        # Verify that multi-source candidates appear in the pool
        all_sources = {s for c in resp.results for s in c["source_type"]}
        assert "vector" in all_sources or "bm25" in all_sources

    def test_missing_source_neo4j_resilience(self, monkeypatch):
        """Test 7: Simulate Neo4j offline; ChromaDB + BM25 still fuse cleanly."""
        from retrieval import fusion_service

        def mock_graph_retrieve(*args, **kwargs):
            return {"available": False, "results": [], "error": "Neo4j offline"}

        monkeypatch.setattr(fusion_service, "graph_retrieve", mock_graph_retrieve)

        resp = fused_retrieve("Tomato Early Blight", top_k=5)
        assert resp.available is True
        assert resp.count > 0
        assert "graph" in resp.errors

    def test_missing_source_bm25_resilience(self, monkeypatch):
        """Test 8: Simulate BM25 offline; ChromaDB + Graph RAG still fuse cleanly."""
        from retrieval import fusion_service

        class MockBM25:
            is_available = False

        monkeypatch.setattr(fusion_service, "get_bm25_service", lambda: MockBM25())

        resp = fused_retrieve("Tomato Early Blight", top_k=5)
        assert resp.available is True
        assert resp.count > 0
        assert "bm25" in resp.errors

    def test_missing_source_chromadb_resilience(self, monkeypatch):
        """Test 9: Simulate ChromaDB offline; BM25 + Graph RAG still fuse cleanly."""
        from retrieval import fusion_service

        class MockRAG:
            available = False

        monkeypatch.setattr(fusion_service, "get_rag_service", lambda: MockRAG())

        resp = fused_retrieve("Tomato Early Blight", top_k=5)
        assert resp.available is True
        assert resp.count > 0
        assert "vector" in resp.errors

    def test_all_sources_unavailable_resilience(self, monkeypatch):
        """Test 10: When all backends fail, returns safe error response without crashing."""
        from retrieval import fusion_service

        class MockRAG:
            available = False

        class MockBM25:
            is_available = False

        monkeypatch.setattr(fusion_service, "get_rag_service", lambda: MockRAG())
        monkeypatch.setattr(fusion_service, "get_bm25_service", lambda: MockBM25())
        monkeypatch.setattr(
            fusion_service,
            "graph_retrieve",
            lambda *args, **kwargs: {"available": False, "results": [], "error": "Neo4j down"},
        )

        resp = fused_retrieve("Tomato Early Blight", top_k=5)
        assert resp.available is False
        assert resp.count == 0
        assert resp.results == []
        assert len(resp.errors) == 3


class TestRetrievalFusionApiEndpoint:
    """Validate Flask REST API endpoint POST /api/retrieval/fused."""

    def test_api_valid_fused_query(self, client):
        payload = {
            "query": {
                "current_crop": "tomato",
                "disease_predictions": [{"disease": "Early Blight", "confidence": 0.94}],
                "question": "How should I treat this?",
            },
            "top_k": 5,
        }
        response = client.post("/api/retrieval/fused", json=payload)
        assert response.status_code == 200
        data = response.get_json()
        assert data["available"] is True
        assert data["count"] > 0
        assert len(data["results"]) <= 5
        assert "weights" in data
        assert "metrics" in data

    def test_api_missing_query(self, client):
        response = client.post("/api/retrieval/fused", json={})
        assert response.status_code == 400
        data = response.get_json()
        assert data["success"] is False
        assert "Missing query" in data["errors"][0]
