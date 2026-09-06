"""
Comprehensive Unit Tests for Evidence Validation Layer.

Tests cover:
1. Relevant evidence verified with complete provenance
2. Irrelevant evidence rejected (crop_mismatch / query_irrelevant)
3. Missing metadata rejected with explicit reason (missing_document_id)
4. Conflicting sources detected and preserved (potential_conflict=True)
5. Graph + document agreement detected (graph_document_agreement=True)
6. Graph/document disagreement detected and both preserved
7. Duplicate Chroma/BM25 chunk unified and tracked in duplicates
8. Current vs recommended crop isolation
9. Missing disease in query does not penalize evidence
10. Graph evidence with non-PDF provenance accepted
11. Empty evidence returns status="insufficient_evidence" cleanly
12. Backend failure handled gracefully (status="validation_failed")
13. Flask API endpoint validation (/api/retrieval/validated)
"""

from __future__ import annotations

import unittest
from unittest.mock import MagicMock, patch

from retrieval.evidence.conflict_detector import ConflictDetector
from retrieval.evidence.deduplicator import EvidenceDeduplicator
from retrieval.evidence.models import ValidatedEvidenceItem, VerifiedContext
from retrieval.evidence.validator import EvidenceValidator


def _make_candidate(
    candidate_id: str,
    text: str,
    crop: str = "Tomato",
    disease: str | None = "Early Blight",
    source_type: list[str] | None = None,
    source: str = "pop-vegetable.pdf",
    document_id: str | None = "doc_69b1fe431995422c",
    page: int | None = 33,
    relevance_score: float = 0.85,
    retrieval_score: float = 0.75,
    reranker_score: float = 2.5,
    chunk_id: str | None = None,
    subject: str | None = None,
    relationship: str | None = None,
    obj: str | None = None,
) -> dict:
    """Helper to build candidate dictionary matching CRAG output schema."""
    s_types = source_type or ["vector"]
    meta = {
        "crop": crop,
        "disease": disease,
        "document_id": document_id,
        "page": page,
        "source": source,
        "chunk_id": chunk_id or candidate_id,
    }
    if subject:
        meta["subject"] = subject
    if relationship:
        meta["relationship"] = relationship
    if obj:
        meta["object"] = obj

    cand = {
        "candidate_id": candidate_id,
        "chunk_id": chunk_id or candidate_id,
        "text": text,
        "content": text,
        "source_type": s_types,
        "source": source,
        "document_id": document_id,
        "page": page,
        "relevance_score": relevance_score,
        "retrieval_score": retrieval_score,
        "reranker_score": reranker_score,
        "metadata": meta,
        "document_metadata": {
            "document_id": document_id,
            "document_title": "Package of Practices for Vegetable Crops",
            "page": page,
            "crop": crop,
            "disease": disease,
        },
        "provenance": {
            "source": source,
            "document_id": document_id,
            "page": page,
            "source_type": s_types,
        },
    }
    if subject:
        cand["subject"] = subject
    if relationship:
        cand["relationship"] = relationship
    if obj:
        cand["object"] = obj

    return cand


class TestEvidenceValidation(unittest.TestCase):
    """Unit test suite for Phase 9 Evidence Validation."""

    def setUp(self):
        self.validator = EvidenceValidator(min_relevance=0.45)

    def test_1_relevant_evidence_verified(self):
        """Test 1: Relevant evidence with full provenance is verified."""
        cand = _make_candidate(
            "cand_1",
            "Tomato Early Blight can be effectively controlled by spraying mancozeb or chlorothalonil.",
            crop="Tomato",
            disease="Early Blight",
            relevance_score=0.88,
        )
        crag_result = {
            "available": True,
            "status": "sufficient_evidence",
            "original_query": "Tomato Early Blight treatment",
            "final_evidence": [cand],
        }
        context = {"current_crop": "Tomato", "primary_disease": "Early Blight"}

        verified_ctx = self.validator.validate(crag_result, context)

        self.assertEqual(verified_ctx.status, "verified")
        self.assertEqual(len(verified_ctx.verified_evidence), 1)
        self.assertEqual(len(verified_ctx.rejected_evidence), 0)
        item = verified_ctx.verified_evidence[0]
        self.assertTrue(item["verified"])
        self.assertEqual(item["candidate_id"], "cand_1")
        self.assertEqual(item["source"], "pop-vegetable.pdf")
        self.assertEqual(item["document_id"], "doc_69b1fe431995422c")
        self.assertEqual(item["page"], 33)

    def test_2_irrelevant_evidence_rejected(self):
        """Test 2: Evidence for a completely different crop is rejected with crop_mismatch."""
        cand = _make_candidate(
            "cand_corn",
            "Corn Turcicum Leaf Blight management requires resistant hybrids and zineb spray.",
            crop="Corn",
            disease="Turcicum Leaf Blight",
            source="maize.pdf",
            relevance_score=0.30,
        )
        crag_result = {
            "available": True,
            "status": "sufficient_evidence",
            "original_query": "Tomato Early Blight treatment",
            "final_evidence": [cand],
        }
        context = {"current_crop": "Tomato", "primary_disease": "Early Blight"}

        verified_ctx = self.validator.validate(crag_result, context)

        self.assertEqual(len(verified_ctx.verified_evidence), 0)
        self.assertEqual(len(verified_ctx.rejected_evidence), 1)
        rej = verified_ctx.rejected_evidence[0]
        self.assertFalse(rej["verified"])
        self.assertIn("crop_mismatch", rej["validation_reasons"])
        self.assertIn("low_relevance", rej["validation_reasons"])

    def test_3_missing_metadata_rejected(self):
        """Test 3: Document candidate with missing document_id is rejected with explicit reason."""
        cand = _make_candidate(
            "cand_no_docid",
            "Tomato Early Blight can be treated with chlorothalonil.",
            crop="Tomato",
            disease="Early Blight",
            document_id=None,  # Missing document_id
            relevance_score=0.85,
        )
        # Ensure metadata also strips document_id
        cand["document_id"] = None
        cand["metadata"]["document_id"] = None
        cand["document_metadata"]["document_id"] = None
        cand["provenance"]["document_id"] = None

        crag_result = {
            "available": True,
            "status": "sufficient_evidence",
            "original_query": "Tomato Early Blight treatment",
            "final_evidence": [cand],
        }
        context = {"current_crop": "Tomato", "primary_disease": "Early Blight"}

        verified_ctx = self.validator.validate(crag_result, context)

        self.assertEqual(len(verified_ctx.verified_evidence), 0)
        self.assertEqual(len(verified_ctx.rejected_evidence), 1)
        rej = verified_ctx.rejected_evidence[0]
        self.assertFalse(rej["verified"])
        self.assertIn("missing_document_id", rej["validation_reasons"])

    def test_4_conflicting_sources_flagged(self):
        """Test 4: Contradictory recommendations trigger conflict flag and both are preserved."""
        c1 = _make_candidate(
            "cand_aff",
            "Spray mancozeb at 2.5 g/lit at first sign of concentric lesions on tomato leaves.",
            crop="Tomato",
            disease="Early Blight",
            relevance_score=0.85,
        )
        c2 = _make_candidate(
            "cand_pro",
            "Do not use mancozeb on tomato crops due to phytotoxicity risks in high heat.",
            crop="Tomato",
            disease="Early Blight",
            relevance_score=0.80,
        )
        crag_result = {
            "available": True,
            "status": "sufficient_evidence",
            "original_query": "Tomato Early Blight chemical management",
            "final_evidence": [c1, c2],
        }
        context = {"current_crop": "Tomato", "primary_disease": "Early Blight"}

        verified_ctx = self.validator.validate(crag_result, context)

        # Both preserved
        self.assertEqual(len(verified_ctx.verified_evidence), 2)
        self.assertEqual(len(verified_ctx.conflicts), 1)
        conflict = verified_ctx.conflicts[0]
        self.assertEqual(conflict["conflict_type"], "contradictory_treatment")
        self.assertIn("cand_aff", conflict["evidence_ids"])
        self.assertIn("cand_pro", conflict["evidence_ids"])
        # Items flagged
        self.assertTrue(verified_ctx.verified_evidence[0]["potential_conflict"])
        self.assertTrue(verified_ctx.verified_evidence[1]["potential_conflict"])
        self.assertEqual(verified_ctx.status, "partially_verified")

    def test_5_graph_document_agreement(self):
        """Test 5: Graph fact and document chunk agreeing on disease relationship are flagged with agreement."""
        c_doc = _make_candidate(
            "cand_doc",
            "Tomato is affected by Early Blight which causes severe foliar damage.",
            crop="Tomato",
            disease="Early Blight",
            source_type=["vector"],
            relevance_score=0.85,
        )
        c_graph = _make_candidate(
            "cand_graph",
            "Tomato is affected by Early Blight.",
            crop="Tomato",
            disease="Early Blight",
            source_type=["graph"],
            subject="Tomato",
            relationship="HAS_DISEASE",
            obj="Early Blight",
            relevance_score=0.90,
        )
        crag_result = {
            "available": True,
            "status": "sufficient_evidence",
            "original_query": "Tomato Early Blight",
            "final_evidence": [c_doc, c_graph],
        }
        context = {"current_crop": "Tomato", "primary_disease": "Early Blight"}

        verified_ctx = self.validator.validate(crag_result, context)

        self.assertEqual(len(verified_ctx.conflicts), 0)
        self.assertEqual(len(verified_ctx.verified_evidence), 2)
        # Agreement detected
        self.assertTrue(verified_ctx.verified_evidence[0]["graph_document_agreement"])
        self.assertTrue(verified_ctx.verified_evidence[1]["graph_document_agreement"])
        self.assertEqual(verified_ctx.validation_summary["agreements"], 2)

    def test_6_graph_document_disagreement(self):
        """Test 6: Graph fact and document asserting conflicting diseases for same crop are flagged and preserved."""
        c_graph = _make_candidate(
            "cand_graph_eb",
            "Tomato is affected by Early Blight.",
            crop="Tomato",
            disease="Early Blight",
            source_type=["graph"],
            subject="Tomato",
            relationship="HAS_DISEASE",
            obj="Early Blight",
            relevance_score=0.85,
        )
        c_doc = _make_candidate(
            "cand_doc_bs",
            "Tomato is affected by Bacterial Spot causing necrotic lesions.",
            crop="Tomato",
            disease="Bacterial Spot",
            source_type=["vector"],
            relevance_score=0.60,
        )
        crag_result = {
            "available": True,
            "status": "sufficient_evidence",
            "original_query": "Tomato Early Blight",
            "final_evidence": [c_graph, c_doc],
        }
        context = {"current_crop": "Tomato", "primary_disease": "Early Blight"}

        verified_ctx = self.validator.validate(crag_result, context)

        # Both sources must remain available
        self.assertGreaterEqual(len(verified_ctx.verified_evidence) + len(verified_ctx.rejected_evidence), 2)
        self.assertEqual(len(verified_ctx.conflicts), 1)
        conflict = verified_ctx.conflicts[0]
        self.assertEqual(conflict["conflict_type"], "graph_document_disagreement")
        self.assertIn("cand_graph_eb", conflict["evidence_ids"])
        self.assertIn("cand_doc_bs", conflict["evidence_ids"])

    def test_7_duplicate_chroma_bm25_chunk(self):
        """Test 7: Duplicate chunks from ChromaDB and BM25 are unified and not double-counted."""
        c_vector = _make_candidate(
            "cand_v1",
            "Tomato spacing should be 60x45 cm for indeterminate varieties.",
            chunk_id="chk_tomato_0042",
            source_type=["vector"],
            relevance_score=0.80,
        )
        c_bm25 = _make_candidate(
            "cand_b1",
            "Tomato spacing should be 60x45 cm for indeterminate varieties.",
            chunk_id="chk_tomato_0042",
            source_type=["bm25"],
            relevance_score=0.78,
        )
        crag_result = {
            "available": True,
            "status": "sufficient_evidence",
            "original_query": "Tomato spacing",
            "final_evidence": [c_vector, c_bm25],
        }
        context = {"current_crop": "Tomato"}

        verified_ctx = self.validator.validate(crag_result, context)

        # 1 unique verified item with merged source_type
        self.assertEqual(len(verified_ctx.verified_evidence), 1)
        self.assertEqual(len(verified_ctx.duplicates), 1)
        dup = verified_ctx.duplicates[0]
        self.assertEqual(dup["duplicate_id"], "cand_b1")
        self.assertEqual(dup["original_id"], "cand_v1")
        # Merged sources
        merged_item = verified_ctx.verified_evidence[0]
        self.assertEqual(merged_item["source_type"], ["bm25", "vector"])

    def test_8_current_vs_recommended_crop_isolation(self):
        """Test 8: Recommended crop (Onion) cannot validate disease evidence for current crop (Tomato)."""
        c_onion = _make_candidate(
            "cand_onion",
            "Onion Purple Blotch can be controlled with mancozeb spray.",
            crop="Onion",
            disease="Purple Blotch",
            relevance_score=0.40,
        )
        crag_result = {
            "available": True,
            "status": "sufficient_evidence",
            "original_query": "Tomato disease management",
            "final_evidence": [c_onion],
        }
        context = {
            "current_crop": "Tomato",
            "recommended_crop": "Onion",
            "primary_disease": "Early Blight",
        }

        verified_ctx = self.validator.validate(crag_result, context)

        self.assertEqual(len(verified_ctx.verified_evidence), 0)
        self.assertEqual(len(verified_ctx.rejected_evidence), 1)
        self.assertIn("crop_mismatch", verified_ctx.rejected_evidence[0]["validation_reasons"])

    def test_9_missing_disease_query_not_penalized(self):
        """Test 9: Cultivation queries without a disease do not fail disease consistency."""
        c_soil = _make_candidate(
            "cand_soil",
            "Tomato requires well-drained loamy soil with pH 6.0 to 7.0 for optimal yield.",
            crop="Tomato",
            disease=None,
            relevance_score=0.86,
        )
        crag_result = {
            "available": True,
            "status": "sufficient_evidence",
            "original_query": "What soil is suitable for tomato?",
            "final_evidence": [c_soil],
        }
        context = {"current_crop": "Tomato", "primary_disease": None}

        verified_ctx = self.validator.validate(crag_result, context)

        self.assertEqual(len(verified_ctx.verified_evidence), 1)
        self.assertEqual(len(verified_ctx.rejected_evidence), 0)
        self.assertTrue(verified_ctx.verified_evidence[0]["verified"])

    def test_10_graph_evidence_non_pdf_provenance(self):
        """Test 10: Graph fact with valid graph provenance is verified even without numeric page number."""
        c_graph = _make_candidate(
            "graph_corn_12",
            "Corn is affected by Turcicum Leaf Blight.",
            crop="Corn",
            disease="Turcicum Leaf Blight",
            source_type=["graph"],
            source="neo4j://localhost:7687",
            document_id="graph_rel_12",
            page=None,  # No numeric PDF page
            subject="Corn",
            relationship="HAS_DISEASE",
            obj="Turcicum Leaf Blight",
            relevance_score=0.88,
        )
        crag_result = {
            "available": True,
            "status": "sufficient_evidence",
            "original_query": "Corn Turcicum Leaf Blight",
            "final_evidence": [c_graph],
        }
        context = {"current_crop": "Corn", "primary_disease": "Turcicum Leaf Blight"}

        verified_ctx = self.validator.validate(crag_result, context)

        self.assertEqual(len(verified_ctx.verified_evidence), 1)
        self.assertTrue(verified_ctx.verified_evidence[0]["verified"])
        self.assertEqual(verified_ctx.verified_evidence[0]["page"], None)

    def test_11_empty_evidence_insufficient(self):
        """Test 11: Empty evidence list returns clean insufficient_evidence container."""
        crag_result = {
            "available": True,
            "status": "insufficient_evidence",
            "original_query": "Unknown crop query",
            "final_evidence": [],
        }

        verified_ctx = self.validator.validate(crag_result, {})

        self.assertEqual(verified_ctx.status, "insufficient_evidence")
        self.assertEqual(len(verified_ctx.verified_evidence), 0)
        self.assertEqual(len(verified_ctx.rejected_evidence), 0)
        self.assertTrue(verified_ctx.available)

    def test_12_backend_failure_graceful(self):
        """Test 12: Upstream CRAG failure produces clean validation_failed result."""
        crag_result = {
            "available": False,
            "status": "retrieval_error",
            "original_query": "Tomato blight",
            "final_evidence": [],
            "errors": {"retrieval": "Neo4j connection timeout"},
        }

        verified_ctx = self.validator.validate(crag_result, {})

        self.assertFalse(verified_ctx.available)
        self.assertEqual(verified_ctx.status, "validation_failed")
        self.assertIn("retrieval", verified_ctx.errors)

    def test_13_api_endpoint_validated(self):
        """Test 13: Validate Flask POST /api/retrieval/validated endpoint."""
        from app import app

        client = app.test_client()

        # 1. Missing query returns 400
        resp_bad = client.post("/api/retrieval/validated", json={})
        self.assertEqual(resp_bad.status_code, 400)
        data_bad = resp_bad.get_json()
        self.assertFalse(data_bad["available"])
        self.assertIn("query", data_bad["errors"])

        # 2. Valid query with mocked service returns 200
        mock_vctx = VerifiedContext(
            available=True,
            status="verified",
            query="Tomato Early Blight",
            effective_query="Tomato Early Blight",
            crag_status="sufficient_evidence",
            crag_confidence=0.88,
            verified_evidence=[{"candidate_id": "c1", "verified": True, "content": "Sample content"}],
            rejected_evidence=[],
            conflicts=[],
            duplicates=[],
            validation_summary={"total": 1, "verified": 1, "rejected": 0, "conflicted": 0, "duplicates": 0, "agreements": 0},
            provenance={},
            latency_ms=12.0,
        )

        with patch("retrieval.evidence_service.validate_retrieval", return_value=mock_vctx):
            resp_good = client.post(
                "/api/retrieval/validated",
                json={
                    "query": "Tomato Early Blight",
                    "crop": "Tomato",
                    "disease": "Early Blight",
                },
            )
            self.assertEqual(resp_good.status_code, 200)
            data_good = resp_good.get_json()
            self.assertTrue(data_good["available"])
            self.assertEqual(data_good["status"], "verified")
            self.assertEqual(len(data_good["verified_evidence"]), 1)


if __name__ == "__main__":
    unittest.main()
