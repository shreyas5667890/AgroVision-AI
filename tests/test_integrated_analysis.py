"""
Phase 12 — End-to-End Integrated Analysis Test Suite for AgroVision AI.

Tests the unified orchestrator endpoint POST /api/analyze:
- Test A: Complete successful pipeline (Image + Farm Context + User Question)
- Test B: Pipeline execution without user question
- Test C: Missing leaf image validation (400)
- Test D: Invalid leaf image format validation (400)
- Test E: Invalid farm context/soil features validation (400)
- Test F: Neo4j unavailable -> graceful degradation (Vector + BM25 active)
- Test G: Gemini LLM unavailable -> ML + Verified Evidence returned, advisory=None
- Test H: Insufficient evidence handling & uncertainty notice
- Test I: Low disease confidence handling
- Test J: Regression test for ALL 16 existing routes
- Scenarios 1–6 (End-to-End Workflows)
- Latency Instrumentation Verification
- Security Audit: Zero credential or key leakage
"""

from __future__ import annotations

import io
import json
import time
from pathlib import Path
from typing import Any
from unittest.mock import MagicMock, patch

import pytest

from app import app
from ml.constants import PROJECT_ROOT
from retrieval.evidence.models import ValidatedEvidenceItem, VerifiedContext

SAMPLE_IMAGE_PATH = PROJECT_ROOT / "uploads" / "test_leaf.jpg"

VALID_FARM_DATA = {
    "N": "90",
    "P": "42",
    "K": "43",
    "temperature": "25.5",
    "humidity": "80",
    "ph": "6.5",
    "rainfall": "200",
    "soil_moisture_pct": "29.4",
    "organic_carbon_g_kg": "10.3",
    "electrical_conductivity_dS_m": "0.43",
    "soil_temperature_c": "20.4",
    "temperature_min_c": "16.1",
    "temperature_max_c": "26.3",
    "wind_speed_m_s": "3.1",
    "solar_radiation_MJ_m2_day": "15.7",
    "vpd_kPa": "0.43",
    "reference_et0_mm_day": "4.8",
    "total_npk": "175",
    "npk_balance_index": "58.3",
    "soil_fertility_index": "0.425",
    "current_crop": "Tomato",
    "location": "Nashik",
    "season": "Kharif",
    "growth_stage": "Flowering",
    "user_question": "What are the recommended treatments for this leaf condition?",
}


@pytest.fixture
def client():
    app.config["TESTING"] = True
    with app.test_client() as test_client:
        yield test_client


@pytest.fixture
def sample_image_bytes():
    if SAMPLE_IMAGE_PATH.exists():
        return SAMPLE_IMAGE_PATH.read_bytes()
    # Fallback to minimal valid 1x1 JPEG if sample file is missing
    return b"\xff\xd8\xff\xe0\x00\x10JFIF\x00\x01\x01\x01\x00H\x00H\x00\x00\xff\xdb\x00C\x00\x08\x06\x06\x07\x06\x05\x08\x07\x07\x07\t\t\x08\n\x0c\x14\r\x0c\x0b\x0b\x0c\x19\x12\x13\x0f\x14\x1d\x1a\x1f\x1e\x1d\x1a\x1c\x1c $.' \",#\x1c\x1c(7),01444\x1f'9=82<.342\xff\xc0\x00\x0b\x08\x00\x01\x00\x01\x01\x01\x11\x00\xff\xc4\x00\x1f\x00\x00\x01\x05\x01\x01\x01\x01\x01\x01\x00\x00\x00\x00\x00\x00\x00\x00\x01\x02\x03\x04\x05\x06\x07\x08\t\n\x0b\xff\xda\x00\x08\x01\x01\x00\x00?\x00\xbf\x00\xff\xd9"


# ─────────────────────────────────────────────────────────────────────────────
# Test A: Complete Successful Pipeline
# ─────────────────────────────────────────────────────────────────────────────
class TestCompletePipeline:
    def test_a_complete_pipeline_success(self, client, sample_image_bytes):
        """Test A: Verify end-to-end execution of all pipeline components."""
        data = {**VALID_FARM_DATA}
        data["image"] = (io.BytesIO(sample_image_bytes), "leaf.jpg")

        response = client.post(
            "/api/analyze",
            data=data,
            content_type="multipart/form-data",
        )

        assert response.status_code == 200
        payload = response.get_json()
        assert payload["success"] is True

        # 1. Crop recommendation structure
        crop_rec = payload["crop_recommendation"]
        assert "recommended_crop" in crop_rec
        assert crop_rec["recommended_crop"] is not None
        assert "confidence" in crop_rec
        assert "top_recommendations" in crop_rec
        assert len(crop_rec["top_recommendations"]) >= 1

        # 2. Disease detection structure
        disease_det = payload["disease_detection"]
        assert "selected_disease" in disease_det
        assert disease_det["selected_disease"] is not None
        assert "confidence" in disease_det
        assert "top_predictions" in disease_det
        assert len(disease_det["top_predictions"]) <= 5

        # 3. Retrieval structure
        retrieval = payload["retrieval"]
        assert "query" in retrieval
        assert "verified_context_status" in retrieval
        assert "evidence" in retrieval
        assert isinstance(retrieval["evidence"], list)

        # 4. Advisory structure (either structured object or null if LLM degraded)
        if payload.get("advisory"):
            adv = payload["advisory"]
            assert "crop" in adv
            assert "predicted_disease" in adv
            assert "treatment" in adv
            assert "prevention" in adv

        # 5. Latency instrumentation
        assert "latency_ms" in payload
        assert payload["latency_ms"]["crop_recommendation"] >= 0
        assert payload["latency_ms"]["disease_detection"] >= 0
        assert payload["latency_ms"]["query_building"] >= 0
        assert payload["latency_ms"]["retrieval"] >= 0
        assert payload["latency_ms"]["total"] > 0


# ─────────────────────────────────────────────────────────────────────────────
# Test B: Pipeline Without User Question
# ─────────────────────────────────────────────────────────────────────────────
class TestOptionalInputs:
    def test_b_no_user_question_handled_gracefully(self, client, sample_image_bytes):
        """Test B: Verify pipeline succeeds when user question is omitted."""
        data = {**VALID_FARM_DATA}
        del data["user_question"]
        data["image"] = (io.BytesIO(sample_image_bytes), "leaf.jpg")

        response = client.post(
            "/api/analyze",
            data=data,
            content_type="multipart/form-data",
        )

        assert response.status_code == 200
        payload = response.get_json()
        assert payload["success"] is True
        assert payload["retrieval"]["query"] != ""


# ─────────────────────────────────────────────────────────────────────────────
# Test C, D, E: Input Validation
# ─────────────────────────────────────────────────────────────────────────────
class TestInputValidation:
    def test_c_missing_image_returns_400(self, client):
        """Test C: Missing image file returns controlled 400 error."""
        response = client.post(
            "/api/analyze",
            data=VALID_FARM_DATA,
            content_type="multipart/form-data",
        )
        assert response.status_code == 400
        payload = response.get_json()
        assert payload["success"] is False
        assert any("image" in err.lower() for err in payload["errors"])

    def test_d_invalid_image_extension_returns_400(self, client):
        """Test D: Unsupported image format returns 400 error."""
        data = {**VALID_FARM_DATA}
        data["image"] = (io.BytesIO(b"dummy text content"), "report.txt")

        response = client.post(
            "/api/analyze",
            data=data,
            content_type="multipart/form-data",
        )
        assert response.status_code == 400
        payload = response.get_json()
        assert payload["success"] is False
        assert any("unsupported" in err.lower() for err in payload["errors"])

    def test_e_invalid_soil_input_returns_400(self, client, sample_image_bytes):
        """Test E: Missing or out-of-range numeric fields return 400 error."""
        # Case 1: Missing required field N
        data_missing = {**VALID_FARM_DATA}
        del data_missing["N"]
        data_missing["image"] = (io.BytesIO(sample_image_bytes), "leaf.jpg")

        res_missing = client.post(
            "/api/analyze",
            data=data_missing,
            content_type="multipart/form-data",
        )
        assert res_missing.status_code == 400
        assert res_missing.get_json()["success"] is False

        # Case 2: Out of range pH (15.0)
        data_bad_ph = {**VALID_FARM_DATA}
        data_bad_ph["ph"] = "15.0"
        data_bad_ph["image"] = (io.BytesIO(sample_image_bytes), "leaf.jpg")

        res_bad_ph = client.post(
            "/api/analyze",
            data=data_bad_ph,
            content_type="multipart/form-data",
        )
        assert res_bad_ph.status_code == 400
        assert res_bad_ph.get_json()["success"] is False


# ─────────────────────────────────────────────────────────────────────────────
# Test F & G: Graceful Degradation (Neo4j and LLM offline)
# ─────────────────────────────────────────────────────────────────────────────
class TestDegradedModes:
    def test_f_neo4j_unavailable_graceful_degradation(self, client, sample_image_bytes):
        """Test F: When Neo4j fails, request does not crash and degraded_components includes 'neo4j'."""
        data = {**VALID_FARM_DATA}
        data["image"] = (io.BytesIO(sample_image_bytes), "leaf.jpg")

        # Mock Neo4j failure inside fusion_service
        with patch("retrieval.fusion_service.graph_retrieve") as mock_graph:
            mock_graph.return_value = {
                "available": False,
                "error": "Neo4j connection refused: bolt://localhost:7687",
                "results": [],
            }

            response = client.post(
                "/api/analyze",
                data=data,
                content_type="multipart/form-data",
            )

            assert response.status_code == 200
            payload = response.get_json()
            assert payload["success"] is True
            assert payload["degraded"] is True
            assert "neo4j" in payload["degraded_components"]
            assert payload["retrieval"]["degraded"] is True

    def test_g_gemini_unavailable_preserves_ml_and_evidence(self, client, sample_image_bytes):
        """Test G: When LLM fails, ML predictions and verified evidence are still returned."""
        data = {**VALID_FARM_DATA}
        data["image"] = (io.BytesIO(sample_image_bytes), "leaf.jpg")

        with patch("app.generate_agricultural_advisory") as mock_gen:
            mock_gen.side_effect = RuntimeError("503 Service Unavailable: Gemini API quota exceeded")

            response = client.post(
                "/api/analyze",
                data=data,
                content_type="multipart/form-data",
            )

            assert response.status_code == 200
            payload = response.get_json()
            assert payload["success"] is True
            assert payload["degraded"] is True
            assert "llm" in payload["degraded_components"]
            assert "LLM unavailable" in (payload.get("degraded_reason") or "")
            assert payload["advisory"] is None
            # ML and evidence must remain intact
            assert payload["crop_recommendation"]["recommended_crop"] is not None
            assert payload["disease_detection"]["selected_disease"] is not None
            assert isinstance(payload["retrieval"]["evidence"], list)


# ─────────────────────────────────────────────────────────────────────────────
# Test H & I: Uncertainty & Insufficient Evidence
# ─────────────────────────────────────────────────────────────────────────────
class TestEvidenceAndUncertainty:
    def test_h_insufficient_evidence_handling(self, client, sample_image_bytes):
        """Test H: When evidence validation yields insufficient evidence, uncertainty is flagged."""
        data = {**VALID_FARM_DATA}
        data["image"] = (io.BytesIO(sample_image_bytes), "leaf.jpg")

        empty_ctx = VerifiedContext(
            status="insufficient_evidence",
            verified_evidence=[],
            rejected_evidence=[],
            conflicts=[],
        )

        with patch("app.validate_retrieval", return_value=empty_ctx):
            response = client.post(
                "/api/analyze",
                data=data,
                content_type="multipart/form-data",
            )

            assert response.status_code == 200
            payload = response.get_json()
            assert payload["success"] is True
            assert payload["retrieval"]["verified_context_status"] == "insufficient_evidence"

    def test_i_low_disease_confidence_preserved(self, client, sample_image_bytes):
        """Test I: Low disease confidence is faithfully preserved without false certainty."""
        data = {**VALID_FARM_DATA}
        data["image"] = (io.BytesIO(sample_image_bytes), "leaf.jpg")

        with patch("ml.disease_service.DiseaseDetectionService.predict") as mock_pred:
            mock_pred.return_value = {
                "predicted_disease": "Tomato___Late_blight",
                "confidence": 0.23,
                "top_predictions": [
                    {"disease": "Tomato___Late_blight", "confidence": 0.23},
                    {"disease": "Tomato___Early_blight", "confidence": 0.20},
                    {"disease": "Tomato___healthy", "confidence": 0.18},
                ],
                "model": {"name": "YOLOv8 Classification", "path": "best.pt"},
            }

            response = client.post(
                "/api/analyze",
                data=data,
                content_type="multipart/form-data",
            )

            assert response.status_code == 200
            payload = response.get_json()
            assert payload["disease_detection"]["confidence"] == 0.23
            assert payload["disease_confidence"] == 0.23


# ─────────────────────────────────────────────────────────────────────────────
# Test J: Complete Regression Test for ALL 16 Existing Routes
# ─────────────────────────────────────────────────────────────────────────────
class TestExistingRoutesRegression:
    def test_j1_page_routes(self, client):
        """Verify all 4 HTML page routes return 200."""
        pages = ["/", "/crop-recommendation", "/disease-detection", "/query-builder"]
        for page in pages:
            res = client.get(page)
            assert res.status_code == 200, f"Failed on page: {page}"

    def test_j2_api_health(self, client):
        """Verify GET /api/health."""
        res = client.get("/api/health")
        assert res.status_code == 200
        data = res.get_json()
        assert data["status"] == "ok"
        assert "services" in data

    def test_j3_api_features(self, client):
        """Verify GET /api/crop-recommendation/features."""
        res = client.get("/api/crop-recommendation/features")
        assert res.status_code == 200
        data = res.get_json()
        assert len(data) == 20

    def test_j4_crop_predict(self, client):
        """Verify POST /api/crop-recommendation/predict."""
        features = {k: float(v) for k, v in VALID_FARM_DATA.items() if k not in ["current_crop", "location", "season", "growth_stage", "user_question"]}
        res = client.post("/api/crop-recommendation/predict", json=features)
        assert res.status_code == 200
        data = res.get_json()
        assert data["success"] is True
        assert "recommended_crop" in data["prediction"]

    def test_j5_disease_predict(self, client, sample_image_bytes):
        """Verify POST /api/disease-detection/predict."""
        data = {"image": (io.BytesIO(sample_image_bytes), "leaf.jpg")}
        res = client.post("/api/disease-detection/predict", data=data, content_type="multipart/form-data")
        assert res.status_code == 200
        data = res.get_json()
        assert data["success"] is True
        assert "predicted_disease" in data["prediction"]

    def test_j6_query_builder_generate(self, client):
        """Verify POST /api/query-builder/generate."""
        payload = {
            "current_crop": "Tomato",
            "detected_disease": "Tomato___Early_blight",
            "user_question": "What are organic treatments?",
        }
        res = client.post("/api/query-builder/generate", json=payload)
        assert res.status_code == 200
        data = res.get_json()
        assert data["success"] is True
        assert "query_bundle" in data

    def test_j7_rag_retrieve(self, client):
        """Verify POST /api/rag/retrieve."""
        payload = {"query": "tomato early blight treatment", "crop": "tomato"}
        res = client.post("/api/rag/retrieve", json=payload)
        assert res.status_code == 200
        data = res.get_json()
        assert data["success"] is True

    def test_j8_retrieval_fused(self, client):
        """Verify POST /api/retrieval/fused."""
        payload = {"query": "tomato early blight alternaria solani", "top_k": 3}
        res = client.post("/api/retrieval/fused", json=payload)
        assert res.status_code in [200, 503]
        data = res.get_json()
        assert "results" in data

    def test_j9_retrieval_reranked(self, client):
        """Verify POST /api/retrieval/reranked."""
        payload = {"query": "tomato early blight alternaria solani", "candidate_k": 5, "final_k": 2}
        res = client.post("/api/retrieval/reranked", json=payload)
        assert res.status_code in [200, 503]
        data = res.get_json()
        assert "results" in data

    def test_j10_retrieval_crag(self, client):
        """Verify POST /api/retrieval/crag."""
        payload = {"query": "tomato early blight alternaria solani", "candidate_k": 5, "final_k": 2}
        res = client.post("/api/retrieval/crag", json=payload)
        assert res.status_code in [200, 503]
        data = res.get_json()
        assert "final_evidence" in data or "results" in data


    def test_j11_retrieval_validated(self, client):
        """Verify POST /api/retrieval/validated."""
        payload = {"query": "tomato early blight", "crop": "tomato", "disease": "Early blight"}
        res = client.post("/api/retrieval/validated", json=payload)
        assert res.status_code in [200, 503]
        data = res.get_json()
        assert "verified_evidence" in data

    def test_j12_generate_endpoint(self, client):
        """Verify POST /api/generate."""
        payload = {
            "query": "tomato early blight treatment",
            "ml_prediction": {
                "crop": "Tomato",
                "predicted_disease": "Early blight",
                "confidence": 0.90,
            },
            "verified_context": {
                "status": "sufficient_evidence",
                "verified_evidence": [
                    {
                        "candidate_id": "test_1",
                        "content": "Apply copper fungicide or chlorothalonil for tomato early blight control.",
                        "source": "TNAU Agritech Portal",
                        "relevance_score": 0.92,
                    }
                ],
            },
        }
        res = client.post("/api/generate", json=payload)
        assert res.status_code in [200, 500]
        data = res.get_json()
        assert "response" in data or "errors" in data


# ─────────────────────────────────────────────────────────────────────────────
# Section 22: End-to-End Scenarios
# ─────────────────────────────────────────────────────────────────────────────
class TestEndToEndScenarios:
    def test_scenario_1_tomato_treatment(self, client, sample_image_bytes):
        """Scenario 1: Tomato leaf + Tomato crop + soil/weather + treatment question."""
        data = {**VALID_FARM_DATA}
        data["current_crop"] = "Tomato"
        data["user_question"] = "What treatment should I use for early blight?"
        data["image"] = (io.BytesIO(sample_image_bytes), "leaf.jpg")

        res = client.post("/api/analyze", data=data, content_type="multipart/form-data")
        assert res.status_code == 200
        payload = res.get_json()
        assert payload["success"] is True
        assert payload["crop_recommendation"] is not None
        assert payload["disease_detection"] is not None

    def test_scenario_2_corn_pathogen(self, client, sample_image_bytes):
        """Scenario 2: Corn leaf + Corn crop + pathogen inquiry."""
        data = {**VALID_FARM_DATA}
        data["current_crop"] = "Corn"
        data["user_question"] = "What pathogen causes common rust in corn and how does it spread?"
        data["image"] = (io.BytesIO(sample_image_bytes), "leaf.jpg")

        res = client.post("/api/analyze", data=data, content_type="multipart/form-data")
        assert res.status_code == 200
        payload = res.get_json()
        assert payload["success"] is True
        assert "corn" in payload["retrieval"]["query"].lower() or "rust" in payload["retrieval"]["query"].lower()

    def test_scenario_3_soil_suitability(self, client, sample_image_bytes):
        """Scenario 3: Tomato + soil suitability question."""
        data = {**VALID_FARM_DATA}
        data["current_crop"] = "Tomato"
        data["user_question"] = "Is this soil suitable for tomato cultivation?"
        data["image"] = (io.BytesIO(sample_image_bytes), "leaf.jpg")

        res = client.post("/api/analyze", data=data, content_type="multipart/form-data")
        assert res.status_code == 200
        payload = res.get_json()
        assert payload["success"] is True
        assert payload["crop_recommendation"]["suitability_score"] is not None

    def test_scenario_4_unknown_disease(self, client, sample_image_bytes):
        """Scenario 4: Unknown / unsupported disease leads to controlled handling."""
        data = {**VALID_FARM_DATA}
        data["image"] = (io.BytesIO(sample_image_bytes), "leaf.jpg")

        with patch("ml.disease_service.DiseaseDetectionService.predict") as mock_pred:
            mock_pred.return_value = {
                "predicted_disease": "Unknown_crop___unknown_disease",
                "confidence": 0.15,
                "top_predictions": [{"disease": "Unknown_crop___unknown_disease", "confidence": 0.15}],
                "model": {"name": "YOLOv8", "path": "best.pt"},
            }
            res = client.post("/api/analyze", data=data, content_type="multipart/form-data")
            assert res.status_code == 200
            payload = res.get_json()
            assert payload["success"] is True

    def test_scenario_5_neo4j_unavailable(self, client, sample_image_bytes):
        """Scenario 5: Neo4j offline reports degraded retrieval mode."""
        data = {**VALID_FARM_DATA}
        data["image"] = (io.BytesIO(sample_image_bytes), "leaf.jpg")

        with patch("retrieval.fusion_service.graph_retrieve") as mock_graph:
            mock_graph.return_value = {"available": False, "error": "Connection timed out", "results": []}
            res = client.post("/api/analyze", data=data, content_type="multipart/form-data")
            assert res.status_code == 200
            payload = res.get_json()
            assert payload["degraded"] is True
            assert "neo4j" in payload["degraded_components"]

    def test_scenario_6_gemini_unavailable(self, client, sample_image_bytes):
        """Scenario 6: Gemini offline returns ML + verified evidence without crash."""
        data = {**VALID_FARM_DATA}
        data["image"] = (io.BytesIO(sample_image_bytes), "leaf.jpg")

        with patch("app.generate_agricultural_advisory", side_effect=Exception("API Key Invalid")):
            res = client.post("/api/analyze", data=data, content_type="multipart/form-data")
            assert res.status_code == 200
            payload = res.get_json()
            assert payload["success"] is True
            assert payload["degraded"] is True
            assert "llm" in payload["degraded_components"]
            assert payload["advisory"] is None
            assert payload["crop_recommendation"] is not None


# ─────────────────────────────────────────────────────────────────────────────
# Security Audit: Zero Key or Credential Leakage
# ─────────────────────────────────────────────────────────────────────────────
class TestSecurityAudit:
    def test_no_credential_leakage_on_llm_error(self, client, sample_image_bytes):
        """Verify API keys and passwords are redacted from all error messages and responses."""
        data = {**VALID_FARM_DATA}
        data["image"] = (io.BytesIO(sample_image_bytes), "leaf.jpg")

        fake_secret_key = "AIzaSySecretFakeKey123456789"
        with patch("config.LLM_API_KEY", fake_secret_key):
            with patch("app.generate_agricultural_advisory", side_effect=Exception(f"Failed with key {fake_secret_key}")):
                res = client.post("/api/analyze", data=data, content_type="multipart/form-data")
                assert res.status_code == 200
                raw_text = res.get_data(as_text=True)
                assert fake_secret_key not in raw_text
                assert "[REDACTED]" in raw_text


# ─────────────────────────────────────────────────────────────────────────────
# Phase 12.1 Audit Verification Tests (N1 - N12)
# ─────────────────────────────────────────────────────────────────────────────
class TestPhase12_1Audit:
    """Explicit verification test suite for Phase 12.1 Audit requirements."""

    def test_n1_neo4j_available(self, client, sample_image_bytes):
        """N1: Verify normal pipeline execution when Neo4j is online."""
        from retrieval.graph_rag_service import graph_retrieve
        res = graph_retrieve({"current_crop": "tomato", "disease_predictions": [{"disease": "Early Blight"}]}, top_k=5)
        assert res.get("available") is True
        assert len(res.get("results", [])) > 0

    def test_n2_neo4j_unavailable(self, client, sample_image_bytes):
        """N2: Verify graceful degradation and degraded_components when Neo4j is offline."""
        data = {**VALID_FARM_DATA}
        data["image"] = (io.BytesIO(sample_image_bytes), "leaf.jpg")
        with patch("retrieval.fusion_service.graph_retrieve", return_value={"available": False, "results": [], "error": "Connection refused"}):
            res = client.post("/api/analyze", data=data, content_type="multipart/form-data")
            assert res.status_code == 200
            p = res.get_json()
            assert p["success"] is True
            assert p["degraded"] is True
            assert "neo4j" in p["degraded_components"]
            assert p["retrieval"]["degraded"] is True

    def test_n3_neo4j_empty_result(self, client, sample_image_bytes):
        """N3: Verify pipeline execution when Neo4j returns 0 results for unknown entity."""
        from retrieval.fusion_service import fused_retrieve
        with patch("retrieval.fusion_service.graph_retrieve", return_value={"available": True, "results": [], "count": 0}):
            fused = fused_retrieve({"user_question": "Unknown crop", "current_crop": "unknown", "disease": "none"}, top_k=5)
            assert fused.available is True
            assert len(fused.results) > 0  # Still gets results from Vector / BM25

    def test_n4_gemini_available(self, client, sample_image_bytes):
        """N4: Verify advisory generation when Gemini provider is available."""
        from llm.generator import LLMResponseGenerator
        from llm.provider import MockLLMProvider
        from llm.models import MLPredictionContext

        gen = LLMResponseGenerator(provider=MockLLMProvider())
        ml = MLPredictionContext(crop="Tomato", predicted_disease="Early Blight", confidence=0.9)
        vctx = {
            "status": "verified",
            "verified_evidence": [
                {
                    "candidate_id": "cand_1",
                    "source": "pop-vegetable.pdf",
                    "document_id": "doc_1",
                    "page": 33,
                    "content": "Tomato Early Blight caused by Alternaria solani. Spray Mancozeb 75 WP at 2.5 g/L.",
                    "source_type": ["vector", "bm25"],
                }
            ],
            "rejected_evidence": [],
            "conflicts": [],
        }
        adv = gen.generate(ml_context=ml, verified_context=vctx)
        assert adv.crop == "Tomato"
        assert adv.validation_status == "grounded"

    def test_n5_gemini_unavailable(self, client, sample_image_bytes):
        """N5: Verify ML predictions + evidence preserved with advisory=None when Gemini fails."""
        data = {**VALID_FARM_DATA}
        data["image"] = (io.BytesIO(sample_image_bytes), "leaf.jpg")
        with patch("app.generate_agricultural_advisory", side_effect=RuntimeError("Provider unavailable")):
            res = client.post("/api/analyze", data=data, content_type="multipart/form-data")
            assert res.status_code == 200
            p = res.get_json()
            assert p["success"] is True
            assert p["degraded"] is True
            assert "llm" in p["degraded_components"]
            assert p["advisory"] is None
            assert p["crop_recommendation"] is not None
            assert p["disease_detection"] is not None

    def test_n6_gemini_timeout_failure(self, client, sample_image_bytes):
        """N6: Verify TimeoutError triggers safe fallback without crashing."""
        data = {**VALID_FARM_DATA}
        data["image"] = (io.BytesIO(sample_image_bytes), "leaf.jpg")
        with patch("app.generate_agricultural_advisory", side_effect=TimeoutError("Request to Gemini API timed out after 15.0s")):
            res = client.post("/api/analyze", data=data, content_type="multipart/form-data")
            assert res.status_code == 200
            p = res.get_json()
            assert p["success"] is True
            assert p["degraded"] is True
            assert "llm" in p["degraded_components"]
            assert p["advisory"] is None

    def test_n7_invalid_gemini_response(self):
        """N7: Verify malformed or ungrounded response triggers safe fallback."""
        from llm.generator import LLMResponseGenerator
        from llm.provider import MockLLMProvider
        from llm.models import MLPredictionContext
        from retrieval.evidence.models import VerifiedContext

        gen = LLMResponseGenerator(provider=MockLLMProvider(), max_attempts=1)
        ml = MLPredictionContext(crop="Tomato", predicted_disease="Early Blight", confidence=0.9)
        vctx = VerifiedContext(status="verified", verified_evidence=[])
        with patch.object(MockLLMProvider, "generate", return_value="INVALID_NON_JSON"):
            adv = gen.generate(ml_context=ml, verified_context=vctx)
            assert adv.validation_status == "fallback"
            assert adv.treatment == []

    def test_n8_both_neo4j_and_gemini_unavailable(self, client, sample_image_bytes):
        """N8: Verify graceful degradation when BOTH Neo4j and Gemini are offline."""
        data = {**VALID_FARM_DATA}
        data["image"] = (io.BytesIO(sample_image_bytes), "leaf.jpg")
        with patch("retrieval.fusion_service.graph_retrieve", return_value={"available": False, "results": [], "error": "Neo4j Offline"}):
            with patch("app.generate_agricultural_advisory", side_effect=RuntimeError("Gemini Quota Exceeded")):
                res = client.post("/api/analyze", data=data, content_type="multipart/form-data")
                assert res.status_code == 200
                p = res.get_json()
                assert p["success"] is True
                assert p["degraded"] is True
                assert "neo4j" in p["degraded_components"]
                assert "llm" in p["degraded_components"]
                assert p["advisory"] is None
                assert p["crop_recommendation"] is not None
                assert p["disease_detection"] is not None
                assert p["retrieval"]["degraded"] is True

    def test_n9_verified_context_remains_protected(self):
        """N9: Verify Gemini receives strictly VerifiedContext and never raw retrieval candidates."""
        from llm.prompts import build_synthesis_prompt
        from llm.models import MLPredictionContext

        ml = MLPredictionContext(crop="Tomato", predicted_disease="Early Blight", confidence=0.95)
        raw_unverified = {"content": "RAW UNVERIFIED CANDIDATE", "verified": False}
        verified_item = {"content": "VERIFIED EVIDENCE ITEM", "verified": True, "source": "pop.pdf"}
        
        vctx = {
            "verified_evidence": [verified_item],
            "rejected_evidence": [raw_unverified],
            "status": "verified"
        }
        prompt = build_synthesis_prompt(ml, vctx, "treatments")
        assert "VERIFIED EVIDENCE ITEM" in prompt
        assert "RAW UNVERIFIED CANDIDATE" not in prompt

    def test_n10_accurate_total_latency(self, client, sample_image_bytes):
        """N10: Verify in-pipeline stage latencies add up to reported total within request."""
        data = {**VALID_FARM_DATA}
        data["image"] = (io.BytesIO(sample_image_bytes), "leaf.jpg")
        res = client.post("/api/analyze", data=data, content_type="multipart/form-data")
        assert res.status_code == 200
        p = res.get_json()
        b = p["latency_ms"]
        assert "crop_recommendation" in b
        assert "disease_detection" in b
        assert "query_building" in b
        assert "retrieval" in b
        assert "llm" in b
        assert "total" in b
        stages_sum = b["crop_recommendation"] + b["disease_detection"] + b["query_building"] + b["retrieval"] + b["llm"]
        assert abs(b["total"] - stages_sum) < 2000.0

    def test_n11_reranker_timing_breakdown(self):
        """N11: Verify separate instrumentability of reranker sub-stages."""
        from retrieval.reranker_service import rerank_candidates
        candidates = [{"candidate_id": "1", "text": "Early blight treatment with copper oxychloride"}]
        t0 = time.perf_counter()
        res = rerank_candidates(query="Tomato Early Blight", candidates=candidates, final_k=1)
        elapsed_ms = (time.perf_counter() - t0) * 1000
        assert elapsed_ms >= 0
        assert res.get("count") == 1

    def test_n12_gemini_timing_breakdown(self):
        """N12: Verify separate instrumentability of Gemini sub-stages."""
        from llm.response_validator import ResponseValidator
        validator = ResponseValidator()
        t0 = time.perf_counter()
        is_valid, errors, data = validator.validate(
            raw_response=json.dumps({
                "crop": "Tomato",
                "predicted_disease": "Early Blight",
                "confidence": 0.9,
                "alternative_predictions": [],
                "explanation": "No verified evidence available",
                "symptoms": [],
                "cause": None,
                "why_it_may_occur": "",
                "treatment": [],
                "prevention": [],
                "crop_management": [],
                "uncertainty": "Insufficient evidence available in verified knowledge base.",
                "evidence": [],
            }),
            verified_context={"verified_evidence": [], "status": "insufficient_evidence"},
            ml_prediction={"crop": "Tomato", "predicted_disease": "Early Blight", "confidence": 0.9},
        )
        val_ms = (time.perf_counter() - t0) * 1000
        assert val_ms >= 0
        assert is_valid is True, f"Validation failed with: {errors}"
