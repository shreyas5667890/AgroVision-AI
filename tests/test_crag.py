"""
Comprehensive Unit Tests for Corrective RAG (CRAG) Layer.

Tests cover:
1. Initial evidence relevant (accepted attempt 1)
2. Initial insufficient evidence triggers intent-preserving rewrite
3. Successful correction (attempt 2 accepted)
4. Max attempts bounded (stops at max_attempts)
5. Infinite loop protection (identical query breaks early)
6. Intent preservation across agricultural categories
7. Crop/disease isolation (current_crop vs recommended_crop)
8. Missing context not hallucinated
9. Backend partial failure resilience
10. Total retrieval failure handling
11. Provenance and metadata preservation
12. API endpoint validation (/api/retrieval/crag)
"""

from __future__ import annotations

import unittest
from unittest.mock import MagicMock, patch

from retrieval.crag.corrective_rag import CorrectiveRAGController
from retrieval.crag.models import CRAGResult, RelevanceAssessment
from retrieval.crag.query_rewriter import QueryRewriter
from retrieval.crag.relevance_checker import RelevanceChecker
from retrieval.reranker.models import RerankedRetrievalResponse


def _make_candidate(
    candidate_id: str,
    text: str,
    reranker_score: float = 2.0,
    crop: str | None = None,
    disease: str | None = None,
    source_type: list[str] | None = None,
) -> dict:
    """Helper to construct a mock reranked candidate dictionary."""
    meta = {
        "topic": "treatment",
        "chunk_id": candidate_id,
    }
    if crop:
        meta["crop"] = crop
    if disease:
        meta["disease"] = disease

    return {
        "candidate_id": candidate_id,
        "text": text,
        "retrieval_score": 0.85,
        "reranker_score": reranker_score,
        "source_type": source_type or ["vector", "bm25"],
        "source": "knowledge_chunk_tomato_01",
        "rank": 1,
        "metadata": meta,
        "provenance": {
            "source_type": source_type or ["vector", "bm25"],
            "retrieval_score": 0.85,
            "reranker_score": reranker_score,
        },
    }



class TestCorrectiveRAG(unittest.TestCase):
    """Unit test suite for Phase 8 Corrective RAG."""

    def setUp(self):
        self.checker = RelevanceChecker(threshold=0.60)
        self.rewriter = QueryRewriter()

    def test_1_crag_initial_evidence_relevant(self):
        """Test 1: Initial evidence is relevant (>= 0.60), accepted on attempt 1."""
        candidate = _make_candidate(
            "chunk_1",
            "Tomato Early Blight can be treated effectively using copper fungicides and chlorothalonil. Remove infected lower leaves.",
            reranker_score=4.5,
            crop="Tomato",
            disease="Early Blight",
        )

        mock_resp = RerankedRetrievalResponse(
            available=True,
            results=[candidate],
            candidates_received=1,
            candidates_scored=1,
            latency_ms=15.0,
        )

        controller = CorrectiveRAGController(threshold=0.60, max_attempts=2)
        with patch("retrieval.crag.corrective_rag.rerank_retrieval", return_value=mock_resp) as mock_retrieval:
            res = controller.execute(
                query="Tomato Early Blight treatment",
                crop="Tomato",
                disease="Early Blight",
            )

        self.assertTrue(res.available)
        self.assertEqual(res.status, "sufficient_evidence")
        self.assertEqual(res.attempts, 1)
        self.assertFalse(res.was_corrected)
        self.assertGreaterEqual(res.confidence_score, 0.60)
        self.assertEqual(len(res.final_evidence), 1)
        self.assertEqual(len(res.trace), 1)
        self.assertEqual(res.trace[0]["action"], "accepted")
        self.assertEqual(mock_retrieval.call_count, 1)

    def test_2_crag_initial_insufficient_triggers_rewrite(self):
        """Test 2: Low relevance evidence triggers query rewrite preserving intent."""
        # Unrelated candidate
        bad_candidate = _make_candidate(
            "chunk_unrelated",
            "Apple scab is caused by Venturia inaequalis affecting apple orchards.",
            reranker_score=-5.0,
            crop="Apple",
            disease="Apple Scab",
        )

        mock_resp = RerankedRetrievalResponse(
            available=True,
            results=[bad_candidate],
            candidates_received=1,
            candidates_scored=1,
            latency_ms=12.0,
        )

        controller = CorrectiveRAGController(
            threshold=0.60,
            max_attempts=2,
        )

        with patch("retrieval.crag.corrective_rag.rerank_retrieval", return_value=mock_resp):
            res = controller.execute(
                query="how to treat tomato disease",
                crop="Tomato",
                disease="Early Blight",
            )

        # Attempt 1 score was below 0.60, so rewrite was triggered
        self.assertTrue(res.was_corrected)
        rewritten = res.rewritten_query
        self.assertIsNotNone(rewritten)
        self.assertIn("Tomato", rewritten)
        self.assertIn("Early Blight", rewritten)
        # Treatment intent preserved
        lower_rewrite = rewritten.lower()
        self.assertTrue(
            any(w in lower_rewrite for w in ["treat", "management", "control", "fungicide", "protection"]),
            f"Expected treatment keyword in rewrite: {lower_rewrite}",
        )

    def test_3_crag_successful_correction(self):
        """Test 3: Initial low score triggers rewrite, attempt 2 succeeds with status='corrected'."""
        bad_cand = _make_candidate("chunk_bad", "General agriculture tractor maintenance.", reranker_score=-6.0)
        good_cand = _make_candidate(
            "chunk_good",
            "Tomato Early Blight management: spray mancozeb or chlorothalonil at first sign of concentric ring spots.",
            reranker_score=5.0,
            crop="Tomato",
            disease="Early Blight",
        )

        resp1 = RerankedRetrievalResponse(
            available=True,
            results=[bad_cand],
            candidates_received=1,
            candidates_scored=1,
            latency_ms=10.0,
        )
        resp2 = RerankedRetrievalResponse(
            available=True,
            results=[good_cand],
            candidates_received=1,
            candidates_scored=1,
            latency_ms=12.0,
        )

        controller = CorrectiveRAGController(threshold=0.60, max_attempts=2)
        with patch("retrieval.crag.corrective_rag.rerank_retrieval", side_effect=[resp1, resp2]) as mock_retrieval:
            res = controller.execute(
                query="tomato spots treatment",
                crop="Tomato",
                disease="Early Blight",
            )

        self.assertTrue(res.available)
        self.assertEqual(res.status, "corrected")
        self.assertEqual(res.attempts, 2)
        self.assertTrue(res.was_corrected)
        self.assertIsNotNone(res.rewritten_query)
        self.assertGreaterEqual(res.confidence_score, 0.60)
        self.assertEqual(len(res.final_evidence), 1)
        self.assertEqual(res.final_evidence[0]["candidate_id"], "chunk_good")
        self.assertEqual(mock_retrieval.call_count, 2)
        self.assertEqual(len(res.trace), 2)
        self.assertEqual(res.trace[0]["action"], "rewritten")
        self.assertEqual(res.trace[1]["action"], "accepted")

    def test_4_crag_max_attempts_bounded(self):
        """Test 4: Low-scoring iterations stop strictly at max_attempts with status='insufficient_evidence'."""
        bad_cand = _make_candidate("chunk_poor", "Completely irrelevant text.", reranker_score=-8.0)
        resp_bad = RerankedRetrievalResponse(
            available=True,
            results=[bad_cand],
            candidates_received=1,
            candidates_scored=1,
            latency_ms=10.0,
        )

        controller = CorrectiveRAGController(threshold=0.60, max_attempts=2)
        mock_rewriter = MagicMock()
        mock_rewriter.rewrite.side_effect = [
            ("unique rewrite attempt 1", "r1"),
            ("unique rewrite attempt 2", "r2"),
        ]
        controller.query_rewriter = mock_rewriter

        with patch("retrieval.crag.corrective_rag.rerank_retrieval", return_value=resp_bad) as mock_retrieval:
            res = controller.execute(
                query="original query",
                crop="Tomato",
            )

        self.assertEqual(res.attempts, 2)
        self.assertEqual(res.status, "insufficient_evidence")
        self.assertEqual(mock_retrieval.call_count, 2)
        self.assertLess(res.confidence_score, 0.60)

    def test_5_crag_infinite_loop_protection(self):
        """Test 5: When rewritten query is identical to current query, loop terminates early."""
        bad_cand = _make_candidate("chunk_poor", "Irrelevant text.", reranker_score=-5.0)
        resp_bad = RerankedRetrievalResponse(
            available=True,
            results=[bad_cand],
            candidates_received=1,
            candidates_scored=1,
            latency_ms=10.0,
        )

        controller = CorrectiveRAGController(threshold=0.60, max_attempts=3)
        mock_rewriter = MagicMock()
        # Rewriter returns the exact same query
        mock_rewriter.rewrite.return_value = ("stuck query", "No changes possible")
        controller.query_rewriter = mock_rewriter

        with patch("retrieval.crag.corrective_rag.rerank_retrieval", return_value=resp_bad) as mock_retrieval:
            res = controller.execute(query="stuck query")

        # Must terminate on attempt 1 because rewrite produced identical query
        self.assertEqual(res.attempts, 1)
        self.assertEqual(res.status, "insufficient_evidence")
        self.assertEqual(mock_retrieval.call_count, 1)
        self.assertEqual(res.trace[0]["action"], "loop_detected_terminate")

    def test_6_crag_intent_preservation(self):
        """Test 6: Query rewriter preserves intent across query categories."""
        categories = [
            ("how to cure tomato blight", "Tomato", "Early Blight", ["treatment", "cure", "fungicide", "control", "management"]),
            ("signs of leaf spot on tomato", "Tomato", "Early Blight", ["symptom", "sign", "spot", "identification", "visual"]),
            ("how to prevent blight infection", "Tomato", "Early Blight", ["prevent", "protection", "management"]),
            ("soil requirements for tomato", "Tomato", None, ["soil", "loam", "drainage", "ph", "suitability", "management"]),
            ("weather humidity impact on blight", "Tomato", "Early Blight", ["weather", "humidity", "temperature", "management"]),
        ]

        for question, crop, disease, expected_intent_terms in categories:
            context = {"current_crop": crop, "primary_disease": disease}
            rewritten_query, reason = self.rewriter.rewrite(question, context)
            rewritten_lower = rewritten_query.lower()
            self.assertIn(crop.lower(), rewritten_lower, f"Crop missing in rewrite: {rewritten_query}")
            if disease:
                self.assertIn(disease.lower(), rewritten_lower, f"Disease missing in rewrite: {rewritten_query}")
            matched_terms = [t for t in expected_intent_terms if t in rewritten_lower]
            self.assertTrue(
                len(matched_terms) > 0,
                f"No intent terms {expected_intent_terms} found in rewritten query: {rewritten_query}",
            )

    def test_7_crag_crop_disease_isolation(self):
        """Test 7: CRAG rewriter and checker evaluate against current_crop, never recommended_crop."""
        # 1. Query rewriter test
        context = {
            "current_crop": "Tomato",
            "recommended_crop": "Rice",
            "primary_disease": "Early Blight",
        }
        rewritten_query, reason = self.rewriter.rewrite("how to treat blight", context)
        self.assertIn("Tomato", rewritten_query)
        self.assertNotIn("Rice", rewritten_query)

        # 2. RelevanceChecker test
        rice_cand = _make_candidate("c_rice", "Rice Blast management guide", crop="Rice", disease="Blast")
        tomato_cand = _make_candidate(
            "c_tomato",
            "Tomato Early Blight management with chlorothalonil",
            crop="Tomato",
            disease="Early Blight",
        )

        eval_rice = self.checker.evaluate_candidate("how to treat blight", rice_cand, context)
        eval_tomato = self.checker.evaluate_candidate("how to treat blight", tomato_cand, context)

        self.assertLessEqual(eval_rice.crop_match_score, 0.1)
        self.assertEqual(eval_tomato.crop_match_score, 1.0)
        self.assertGreater(eval_tomato.overall_score, eval_rice.overall_score)


    def test_8_crag_no_hallucinated_missing_context(self):
        """Test 8: Missing context is not fabricated in the rewritten query."""
        context = {
            "current_crop": "Tomato",
            # soil, weather, N, P, K, pH are completely absent
        }
        rewritten_query, reason = self.rewriter.rewrite("tomato disease control", context)

        # Assert no hallucinated values like specific pH numbers or weather values
        for hallucination in ["pH 6.5", "25°C", "nitrogen 50", "humidity 80%", "clay loam"]:
            self.assertNotIn(hallucination, rewritten_query)
        # Reason should mention crop='tomato'
        self.assertIn("crop='tomato'", reason.lower())

    def test_9_crag_backend_partial_failure_resilience(self):
        """Test 9: Partial retrieval failure (e.g. Graph down) is handled gracefully."""
        cand = _make_candidate(
            "c1",
            "Tomato Early Blight symptoms include dark concentric rings.",
            reranker_score=3.5,
            source_type=["vector"],
        )
        resp_partial = RerankedRetrievalResponse(
            available=True,
            results=[cand],
            candidates_received=1,
            candidates_scored=1,
            errors={"graph": "Neo4j connection timeout"},
            latency_ms=25.0,
        )

        controller = CorrectiveRAGController(threshold=0.55)
        with patch("retrieval.crag.corrective_rag.rerank_retrieval", return_value=resp_partial):
            res = controller.execute(query="Tomato Early Blight symptoms", crop="Tomato")

        self.assertTrue(res.available)
        self.assertEqual(res.status, "sufficient_evidence")
        self.assertEqual(len(res.final_evidence), 1)
        self.assertIn("graph", res.errors)

    def test_10_crag_total_retrieval_failure_handling(self):
        """Test 10: Total retrieval failure produces clean error response without unhandled exceptions."""
        controller = CorrectiveRAGController(threshold=0.60, max_attempts=2)
        with patch(
            "retrieval.crag.corrective_rag.rerank_retrieval",
            side_effect=RuntimeError("Total network failure"),
        ):
            res = controller.execute(query="Tomato Early Blight")

        self.assertFalse(res.available)
        self.assertEqual(res.status, "insufficient_evidence")
        self.assertEqual(res.confidence_score, 0.0)
        self.assertEqual(len(res.final_evidence), 0)
        self.assertIn("retrieval", res.errors)

    def test_11_crag_provenance_preservation(self):
        """Test 11: Final evidence items preserve all provenance, scores, and metadata fields."""
        cand = _make_candidate(
            "chunk_prov_42",
            "Tomato Early Blight cultural control involves wide spacing and drip irrigation.",
            reranker_score=4.0,
            crop="Tomato",
            disease="Early Blight",
            source_type=["vector", "bm25", "graph"],
        )
        resp = RerankedRetrievalResponse(
            available=True,
            results=[cand],
            candidates_received=1,
            candidates_scored=1,
            latency_ms=18.0,
        )

        controller = CorrectiveRAGController(threshold=0.60)
        with patch("retrieval.crag.corrective_rag.rerank_retrieval", return_value=resp):
            res = controller.execute(
                query="Tomato Early Blight culture",
                crop="Tomato",
                disease="Early Blight",
            )

        self.assertEqual(len(res.final_evidence), 1)
        evidence = res.final_evidence[0]
        self.assertEqual(evidence["candidate_id"], "chunk_prov_42")
        self.assertIn("relevance_score", evidence)
        self.assertIn("reranker_score", evidence)
        self.assertIn("relevance_breakdown", evidence)
        self.assertIn("provenance", evidence)
        self.assertEqual(evidence["provenance"]["source_type"], ["vector", "bm25", "graph"])

    def test_12_crag_api_endpoint(self):
        """Test 12: Validate Flask POST /api/retrieval/crag endpoint."""
        from app import app

        client = app.test_client()

        # 1. Missing query should return 400
        resp_bad = client.post("/api/retrieval/crag", json={})
        self.assertEqual(resp_bad.status_code, 400)
        data_bad = resp_bad.get_json()
        self.assertFalse(data_bad["available"])
        self.assertIn("query", data_bad["errors"])

        # 2. Valid query with mocked service should return 200
        mock_result = CRAGResult(
            available=True,
            original_query="Tomato Early Blight",
            effective_query="Tomato Early Blight",
            status="sufficient_evidence",
            attempts=1,
            relevance={"score": 0.82, "threshold": 0.60, "relevant": True},
            final_evidence=[{"candidate_id": "c1", "text": "Sample text", "relevance_score": 0.82}],
            correction={"performed": False, "rewritten_query": None, "reason": None},
            trace=[],
            errors={},
            latency_ms=22.0,
        )

        with patch("retrieval.crag_service.execute_crag", return_value=mock_result):
            resp_good = client.post(
                "/api/retrieval/crag",
                json={
                    "query": "Tomato Early Blight",
                    "crop": "Tomato",
                    "disease": "Early Blight",
                },
            )
            self.assertEqual(resp_good.status_code, 200)
            data_good = resp_good.get_json()
            self.assertTrue(data_good["available"])
            self.assertEqual(data_good["status"], "sufficient_evidence")
            self.assertEqual(data_good["attempts"], 1)
            self.assertEqual(len(data_good["final_evidence"]), 1)


if __name__ == "__main__":
    unittest.main()
