"""
Comprehensive Unit Tests for Cross-Encoder Reranker Layer.

Tests lazy loading, candidate validation, document and graph formatting,
batch prediction, descending score sorting, rank assignment, metadata and provenance
preservation, score separation, error handling, and deterministic ordering.
"""

from __future__ import annotations

import unittest
from unittest.mock import MagicMock, patch

from retrieval.reranker.formatter import format_candidate_text, validate_candidate
from retrieval.reranker.models import RerankedCandidate, RerankedRetrievalResponse
from retrieval.reranker.reranker import CrossEncoderReranker
from retrieval.reranker_service import rerank_candidates, rerank_retrieval


class TestCrossEncoderReranker(unittest.TestCase):
    """Unit test suite for CrossEncoderReranker and formatting utilities."""

    def test_1_model_lazy_initialization(self):
        """Test 1: Verify model is not loaded at __init__ and is reused across calls."""
        reranker = CrossEncoderReranker(model_name="mock-model")
        self.assertIsNone(reranker._model)

        mock_ce_instance = MagicMock()
        with patch("sentence_transformers.CrossEncoder", return_value=mock_ce_instance) as mock_ce_class:
            m1 = reranker.model
            m2 = reranker.model
            self.assertIs(m1, m2)
            self.assertEqual(mock_ce_class.call_count, 1)

    def test_2_candidate_validation(self):
        """Test 2: Test candidate validation rejects invalid items and accepts valid ones."""
        # None
        valid, reason = validate_candidate(None)
        self.assertFalse(valid)

        # Missing candidate_id
        valid, reason = validate_candidate({"text": "Valid text but no ID"})
        self.assertFalse(valid)

        # Empty document text
        valid, reason = validate_candidate({"candidate_id": "c1", "text": "   "})
        self.assertFalse(valid)

        # Graph candidate with missing fields
        valid, reason = validate_candidate({
            "candidate_id": "c2",
            "source_type": ["graph"],
            "subject": "Tomato",
            # missing relationship and object
        })
        self.assertFalse(valid)

        # Valid document candidate
        valid, reason = validate_candidate({
            "candidate_id": "c3",
            "text": "Apply copper oxychloride at 2.5 g/L.",
            "source_type": ["vector"],
        })
        self.assertTrue(valid)

        # Valid graph candidate via triple
        valid, reason = validate_candidate({
            "candidate_id": "c4",
            "source_type": ["graph"],
            "subject": "Tomato",
            "relationship": "HAS_DISEASE",
            "object": "Early Blight",
        })
        self.assertTrue(valid)

        # Valid graph candidate via fact statement
        valid, reason = validate_candidate({
            "candidate_id": "c5",
            "source_type": ["graph"],
            "fact": "Tomato Early Blight is caused by Alternaria solani.",
        })
        self.assertTrue(valid)

    def test_3_document_candidate_formatting(self):
        """Test 3: Verify document candidate text is extracted cleanly."""
        candidate = {
            "candidate_id": "doc_1",
            "source_type": ["vector", "bm25"],
            "text": "  Mancozeb 75 WP @ 2.0 kg/ha is recommended.  \n",
        }
        formatted = format_candidate_text(candidate)
        self.assertEqual(formatted, "Mancozeb 75 WP @ 2.0 kg/ha is recommended.")

    def test_4_graph_candidate_formatting(self):
        """Test 4: Verify graph canonical triple is converted to natural factual text."""
        # CAUSED_BY template
        c1 = {
            "candidate_id": "g1",
            "source_type": ["graph"],
            "subject": "Early Blight",
            "relationship": "CAUSED_BY",
            "object": "Alternaria solani",
        }
        self.assertEqual(
            format_candidate_text(c1),
            "Early Blight is caused by Alternaria solani.",
        )

        # TREATED_WITH template
        c2 = {
            "candidate_id": "g2",
            "source_type": ["graph"],
            "subject": "Early Blight",
            "relationship": "TREATED_WITH",
            "object": "Mancozeb spray",
        }
        self.assertEqual(
            format_candidate_text(c2),
            "Early Blight is treated with Mancozeb spray.",
        )

        # Custom / fallback relationship
        c3 = {
            "candidate_id": "g3",
            "source_type": ["graph"],
            "subject": "Tomato",
            "relationship": "GROWS_IN_SOIL",
            "object": "Loamy soil",
        }
        self.assertEqual(
            format_candidate_text(c3),
            "Tomato grows in soil Loamy soil.",
        )

    def test_5_mixed_candidates_scoring(self):
        """Test 5: Verify document chunks and graph facts can be scored together."""
        reranker = CrossEncoderReranker(model_name="mock-model")
        mock_model = MagicMock()
        mock_model.predict.return_value = [2.5, 4.1]
        reranker._model = mock_model

        candidates = [
            {
                "candidate_id": "doc_chk_1",
                "source_type": ["vector"],
                "text": "Chemical treatment guidelines.",
                "score": 0.65,
            },
            {
                "candidate_id": "graph_fact_1",
                "source_type": ["graph"],
                "subject": "Early Blight",
                "relationship": "CAUSED_BY",
                "object": "Alternaria solani",
                "score": 0.70,
            },
        ]

        response = reranker.rerank_candidates(
            query="What causes Early Blight?",
            candidates=candidates,
            final_k=2,
        )

        self.assertTrue(response.available)
        self.assertEqual(response.count, 2)
        # Graph fact scored higher (4.1 > 2.5) -> should be rank 1
        self.assertEqual(response.results[0]["candidate_id"], "graph_fact_1")
        self.assertEqual(response.results[0]["rank"], 1)
        self.assertEqual(response.results[1]["candidate_id"], "doc_chk_1")
        self.assertEqual(response.results[1]["rank"], 2)

    def test_6_batch_inference_execution(self):
        """Test 6: Verify all candidate pairs are sent in a single batch call."""
        reranker = CrossEncoderReranker(model_name="mock-model")
        mock_model = MagicMock()
        mock_model.predict.return_value = [1.0, 2.0, 3.0]
        reranker._model = mock_model

        candidates = [
            {"candidate_id": f"c_{i}", "text": f"Text {i}", "source_type": ["vector"]}
            for i in range(3)
        ]

        reranker.rerank_candidates(query="Test Query", candidates=candidates, batch_size=16)

        self.assertEqual(mock_model.predict.call_count, 1)
        args, kwargs = mock_model.predict.call_args
        pairs = args[0]
        self.assertEqual(len(pairs), 3)
        self.assertEqual(pairs[0], ("Test Query", "Text 0"))
        self.assertEqual(kwargs.get("batch_size"), 16)

    def test_7_sorting(self):
        """Test 7: Verify candidates are sorted descending by CrossEncoder score."""
        reranker = CrossEncoderReranker(model_name="mock-model")
        mock_model = MagicMock()
        # candidate A -> 1.2, candidate B -> 3.7, candidate C -> 2.1
        mock_model.predict.return_value = [1.2, 3.7, 2.1]
        reranker._model = mock_model

        candidates = [
            {"candidate_id": "A", "text": "Text A", "source_type": ["vector"]},
            {"candidate_id": "B", "text": "Text B", "source_type": ["vector"]},
            {"candidate_id": "C", "text": "Text C", "source_type": ["vector"]},
        ]

        response = reranker.rerank_candidates("query", candidates, final_k=3)
        ids = [r["candidate_id"] for r in response.results]
        self.assertEqual(ids, ["B", "C", "A"])

    def test_8_rank_assignment(self):
        """Test 8: Verify 1-indexed sequential rank assignment (1, 2, 3)."""
        reranker = CrossEncoderReranker(model_name="mock-model")
        mock_model = MagicMock()
        mock_model.predict.return_value = [3.5, 1.2, 2.4]
        reranker._model = mock_model

        candidates = [
            {"candidate_id": "c1", "text": "T1", "source_type": ["vector"]},
            {"candidate_id": "c2", "text": "T2", "source_type": ["vector"]},
            {"candidate_id": "c3", "text": "T3", "source_type": ["vector"]},
        ]

        response = reranker.rerank_candidates("query", candidates, final_k=3)
        ranks = [r["rank"] for r in response.results]
        self.assertEqual(ranks, [1, 2, 3])

    def test_9_final_k_slicing(self):
        """Test 9: Verify exactly final_k results returned from larger candidate pool."""
        reranker = CrossEncoderReranker(model_name="mock-model")
        mock_model = MagicMock()
        mock_model.predict.return_value = list(range(20))
        reranker._model = mock_model

        candidates = [
            {"candidate_id": f"c_{i}", "text": f"Chunk {i}", "source_type": ["vector"]}
            for i in range(20)
        ]

        response = reranker.rerank_candidates("query", candidates, final_k=5)
        self.assertEqual(len(response.results), 5)
        self.assertEqual(response.final_k, 5)
        self.assertEqual(response.candidate_k, 20)

    def test_10_candidate_k_propagation(self):
        """Test 10: Verify candidate_k parameter correctly bounds fusion retrieval."""
        mock_fused_resp = MagicMock()
        mock_fused_resp.available = True
        mock_fused_resp.results = [
            {"candidate_id": f"c_{i}", "text": f"T{i}", "source_type": ["vector"], "score": 0.5}
            for i in range(10)
        ]

        with patch("retrieval.reranker_service.fused_retrieve", return_value=mock_fused_resp) as mock_fuse:
            with patch("retrieval.reranker_service.get_reranker") as mock_get_r:
                mock_r_instance = MagicMock()
                mock_r_instance.rerank_candidates.return_value = RerankedRetrievalResponse(
                    available=True, results=[], candidate_k=10, final_k=3
                )
                mock_get_r.return_value = mock_r_instance

                rerank_retrieval("query", candidate_k=10, final_k=3)
                mock_fuse.assert_called_once()
                kwargs = mock_fuse.call_args[1]
                self.assertEqual(kwargs.get("top_k"), 10)

    def test_11_metadata_preservation(self):
        """Test 11: Verify document metadata, chunk IDs, and source scores survive reranking."""
        reranker = CrossEncoderReranker(model_name="mock-model")
        mock_model = MagicMock()
        mock_model.predict.return_value = [4.2]
        reranker._model = mock_model

        candidate = {
            "candidate_id": "chk_doc_001",
            "chunk_id": "chk_doc_001",
            "text": "Spray chlorothalonil or mancozeb.",
            "source_type": ["vector", "bm25"],
            "source_count": 2,
            "score": 0.742,
            "source_scores": {"vector": 0.8, "bm25": 10.5},
            "normalized_scores": {"vector": 0.75, "bm25": 0.70},
            "document_metadata": {"document_id": "doc_123", "page": 14, "crop": "tomato"},
            "provenance": {"source": "pop-vegetable.pdf", "page": 14},
        }

        response = reranker.rerank_candidates("query", [candidate], final_k=1)
        res = response.results[0]

        self.assertEqual(res["chunk_id"], "chk_doc_001")
        self.assertEqual(res["source_type"], ["vector", "bm25"])
        self.assertEqual(res["source_count"], 2)
        self.assertEqual(res["metadata"]["document_metadata"]["crop"], "tomato")
        self.assertEqual(res["metadata"]["provenance"]["source"], "pop-vegetable.pdf")
        self.assertEqual(res["metadata"]["source_scores"]["bm25"], 10.5)

    def test_12_graph_provenance_preservation(self):
        """Test 12: Verify graph entities, page, document_id, and raw_evidence survive."""
        reranker = CrossEncoderReranker(model_name="mock-model")
        mock_model = MagicMock()
        mock_model.predict.return_value = [5.1]
        reranker._model = mock_model

        candidate = {
            "candidate_id": "fact_early_blight_pathogen",
            "source_type": ["graph"],
            "subject": "Early Blight",
            "relationship": "CAUSED_BY",
            "object": "Alternaria solani",
            "score": 0.65,
            "metadata": {
                "document_id": "doc_69b1fe431995422c",
                "source": "pop-vegetable.pdf",
                "page": 33,
                "organization": "Directorate of Extension, SKUAST-Jammu",
                "raw_evidence": "Early Blight is caused by Alternaria solani.",
            },
        }

        response = reranker.rerank_candidates("query", [candidate], final_k=1)
        res = response.results[0]

        self.assertEqual(res["metadata"]["subject"], "Early Blight")
        self.assertEqual(res["metadata"]["relationship"], "CAUSED_BY")
        self.assertEqual(res["metadata"]["object"], "Alternaria solani")
        self.assertEqual(res["metadata"]["page"], 33)
        self.assertEqual(res["metadata"]["raw_evidence"], "Early Blight is caused by Alternaria solani.")

    def test_13_reranker_score_separation(self):
        """Test 13: Verify retrieval_score != reranker_score and original fusion score is unmutated."""
        reranker = CrossEncoderReranker(model_name="mock-model")
        mock_model = MagicMock()
        mock_model.predict.return_value = [4.8123]
        reranker._model = mock_model

        candidate = {
            "candidate_id": "c1",
            "text": "Valid candidate text.",
            "source_type": ["vector"],
            "score": 0.6543,
        }

        response = reranker.rerank_candidates("query", [candidate], final_k=1)
        res = response.results[0]

        self.assertAlmostEqual(res["retrieval_score"], 0.6543, places=4)
        self.assertAlmostEqual(res["reranker_score"], 4.8123, places=4)
        self.assertNotEqual(res["retrieval_score"], res["reranker_score"])

    def test_14_model_unavailable_graceful_handling(self):
        """Test 14: Simulate model loading failure and verify error response."""
        reranker = CrossEncoderReranker(model_name="nonexistent-model")
        reranker._model_load_error = "Model weights not found"

        candidates = [{"candidate_id": "c1", "text": "Valid text", "source_type": ["vector"]}]
        response = reranker.rerank_candidates("query", candidates, final_k=1)

        self.assertFalse(response.available)
        self.assertEqual(response.count, 0)
        self.assertIn("model", response.errors)
        self.assertEqual(response.errors["model"], "Model weights not found")

    def test_15_empty_candidate_pool(self):
        """Test 15: Verify empty candidate pool returns cleanly without calling model."""
        reranker = CrossEncoderReranker(model_name="mock-model")
        mock_model = MagicMock()
        reranker._model = mock_model

        response = reranker.rerank_candidates("query", [], final_k=5)

        self.assertTrue(response.available)
        self.assertEqual(response.count, 0)
        self.assertEqual(response.candidates_received, 0)
        self.assertEqual(mock_model.predict.call_count, 0)

    def test_16_deterministic_mocked_ranking(self):
        """Test 16: Run identical scores twice and verify deterministic ordering."""
        reranker = CrossEncoderReranker(model_name="mock-model")
        mock_model = MagicMock()
        mock_model.predict.return_value = [2.0, 5.0, 1.0, 5.0]
        reranker._model = mock_model

        candidates = [
            {"candidate_id": "c1", "text": "T1", "source_type": ["vector"], "score": 0.3},
            {"candidate_id": "c2", "text": "T2", "source_type": ["vector"], "score": 0.8},
            {"candidate_id": "c3", "text": "T3", "source_type": ["vector"], "score": 0.2},
            {"candidate_id": "c4", "text": "T4", "source_type": ["vector"], "score": 0.7},
        ]

        resp1 = reranker.rerank_candidates("query", candidates, final_k=4)
        resp2 = reranker.rerank_candidates("query", candidates, final_k=4)

        order1 = [(r["rank"], r["candidate_id"], r["reranker_score"]) for r in resp1.results]
        order2 = [(r["rank"], r["candidate_id"], r["reranker_score"]) for r in resp2.results]
        self.assertEqual(order1, order2)
        # Ties between c2 and c4 (both 5.0) resolved by higher retrieval_score (c2 has 0.8 > c4 with 0.7)
        self.assertEqual(order1[0][1], "c2")
        self.assertEqual(order1[1][1], "c4")


if __name__ == "__main__":
    unittest.main()
