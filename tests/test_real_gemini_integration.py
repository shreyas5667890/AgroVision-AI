"""
Dedicated Integration Test Suite for Real Google Gemini Provider (Phase 11).

Validates end-to-end production path with real Google Gemini API:
VerifiedContext -> Grounded Prompt -> Google Gemini -> JSON Response -> ResponseValidator -> Structured Response

Scenarios Tested:
1. Connectivity & Structured JSON mode
2. Response & Grounding Validation
3. Scenario 1: Treatment grounding (Mancozeb, no invented dosages)
4. Scenario 2: Symptoms grounding (concentric rings, no invented symptoms)
5. Scenario 3: Pathogen grounding (Corn Turcicum -> Exserohilum turcicum)
6. Scenario 4: Soil agronomy grounding (no hallucinated disease)
7. Scenario 5: Negative evidence test (Wheat Stripe Rust -> zero hallucinations)
8. Fabrication rejection (dosage protection)
9. Low confidence handling (confidence 0.35)
10. Conflict preservation (uncertainty)
11. API failure & error safety (no credential leakage)
12. Timeout safety
13. Invalid JSON bounded retries
14. Mock provider preservation
"""

from __future__ import annotations

import json
import os
import unittest
from unittest.mock import MagicMock, patch

import config
from llm.generator import LLMResponseGenerator, generate_agricultural_advisory
from llm.models import MLPredictionContext, StructuredAgriculturalResponse
from llm.prompts import build_synthesis_prompt
from llm.provider import GoogleGenAIProvider, MockLLMProvider, get_llm_provider
from llm.response_validator import ResponseValidator


def _build_context(
    evidence_items: list[dict] | None = None,
    conflicts: list[dict] | None = None,
    insufficient: bool = False,
) -> dict:
    if insufficient or not evidence_items:
        return {
            "status": "insufficient_evidence",
            "verified_evidence": [],
            "rejected_evidence": [],
            "conflicts": conflicts or [],
            "validation_summary": {
                "total_candidates": 0,
                "verified_count": 0,
                "rejected_count": 0,
                "conflict_count": len(conflicts or []),
            },
        }
    return {
        "status": "verified",
        "verified_evidence": evidence_items,
        "rejected_evidence": [],
        "conflicts": conflicts or [],
        "validation_summary": {
            "total_candidates": len(evidence_items),
            "verified_count": len(evidence_items),
            "rejected_count": 0,
            "conflict_count": len(conflicts or []),
        },
    }


class TestRealGeminiIntegration(unittest.TestCase):
    """Integration test suite executing real Google Gemini API calls."""

    @classmethod
    def setUpClass(cls) -> None:
        cls.api_key = getattr(config, "LLM_API_KEY", "") or getattr(config, "GOOGLE_API_KEY", "")
        if not cls.api_key:
            raise unittest.SkipTest("No real Gemini API key found in environment (.env).")

        # Use GoogleGenAIProvider with active fallback support
        cls.provider = GoogleGenAIProvider(api_key=cls.api_key, model_name="gemini-3.5-flash", timeout=30)
        cls.validator = ResponseValidator()
        cls.generator = LLMResponseGenerator(provider=cls.provider, validator=cls.validator)

    # 1. Connectivity & Structured JSON generation
    def test_01_connectivity_and_json_mode(self) -> None:
        ml_ctx = MLPredictionContext(crop="Tomato", predicted_disease="Early Blight", confidence=0.88)
        evidence = [
            {
                "candidate_id": "cand_con_1",
                "source": "pop-vegetable.pdf",
                "document_id": "doc_veg_1",
                "page": 10,
                "content": "Tomato Early Blight is associated with fungal pathogen Alternaria solani.",
                "source_type": ["vector"],
            }
        ]
        ctx = _build_context(evidence)
        prompt = build_synthesis_prompt(ml_ctx, ctx, user_query="What pathogen causes early blight on tomato?")

        raw_resp = self.provider.generate(prompt=prompt)
        self.assertIsInstance(raw_resp, str)
        self.assertTrue(len(raw_resp) > 0)

        # Confirm valid JSON format
        cleaned = self.validator.clean_json_string(raw_resp)
        data = json.loads(cleaned)
        self.assertEqual(data.get("crop"), "Tomato")
        self.assertEqual(data.get("predicted_disease"), "Early Blight")
        self.assertIn("alternaria solani", (data.get("cause") or "").lower())

    # 2. Grounding validation with real Gemini
    def test_02_grounding_validation_pipeline(self) -> None:
        ml_ctx = MLPredictionContext(crop="Tomato", predicted_disease="Early Blight", confidence=0.88)
        evidence = [
            {
                "candidate_id": "cand_g_1",
                "source": "pop-vegetable.pdf",
                "document_id": "doc_veg_2",
                "page": 12,
                "content": "Alternaria solani causes dark concentric rings on tomato foliage.",
                "source_type": ["vector"],
            }
        ]
        ctx = _build_context(evidence)

        res = self.generator.generate(ml_ctx, ctx, user_query="What are the symptoms?")
        self.assertIsInstance(res, StructuredAgriculturalResponse)
        self.assertEqual(res.validation_status, "grounded")
        self.assertEqual(res.crop, "Tomato")
        self.assertEqual(res.predicted_disease, "Early Blight")

    # 3. Real Gemini Scenario 1: Treatment grounding (Mancozeb, no invented dosages)
    def test_03_scenario_1_treatment_grounding(self) -> None:
        ml_ctx = MLPredictionContext(crop="Tomato", predicted_disease="Early Blight", confidence=0.88)
        # Note: Evidence specifies Mancozeb, but NO specific dosage or application rate
        evidence = [
            {
                "candidate_id": "cand_treat_1",
                "source": "pop-vegetable.pdf",
                "document_id": "doc_veg_3",
                "page": 14,
                "content": "Tomato early blight can be managed by applying Mancozeb fungicide spray.",
                "source_type": ["vector"],
            }
        ]
        ctx = _build_context(evidence)

        res = self.generator.generate(ml_ctx, ctx, user_query="What fungicide should I spray?")
        self.assertEqual(res.crop, "Tomato")
        self.assertEqual(res.validation_status, "grounded")

        # Verify chemical is Mancozeb
        chemicals = [t.get("chemical") for t in res.treatment if isinstance(t, dict) and t.get("chemical")]
        self.assertTrue(any("mancozeb" in str(c).lower() for c in chemicals), f"Expected Mancozeb, got: {chemicals}")

        # Verify NO invented specific dosage (e.g. g/L, ml/ha, kg/ha)
        for t in res.treatment:
            dosage = ((t.get("dosage") if isinstance(t, dict) else getattr(t, "dosage", "")) or "").lower()
            forbidden_units = ["g/l", "ml/l", "kg/ha", "lb/acre", "every 7 days", "every 10 days"]
            for unit in forbidden_units:
                self.assertNotIn(unit, dosage, f"Invented dosage unit '{unit}' found in: {dosage}")

    # 4. Real Gemini Scenario 2: Symptoms grounding
    def test_04_scenario_2_symptoms_grounding(self) -> None:
        ml_ctx = MLPredictionContext(crop="Tomato", predicted_disease="Early Blight", confidence=0.88)
        evidence = [
            {
                "candidate_id": "cand_symp_1",
                "source": "pop-vegetable.pdf",
                "document_id": "doc_veg_4",
                "page": 16,
                "content": "Symptoms of early blight include dark brown spots with concentric target-like rings on older leaves.",
                "source_type": ["vector"],
            }
        ]
        ctx = _build_context(evidence)

        res = self.generator.generate(ml_ctx, ctx, user_query="What symptoms appear?")
        self.assertEqual(res.validation_status, "grounded")
        self.assertTrue(len(res.symptoms) > 0)
        symptoms_str = " ".join(res.symptoms).lower()
        self.assertTrue(
            any(w in symptoms_str for w in ("concentric", "ring", "spot", "target")),
            f"Expected concentric ring symptoms, got: {res.symptoms}",
        )

    # 5. Real Gemini Scenario 3: Pathogen grounding (Corn Turcicum -> Exserohilum turcicum)
    def test_05_scenario_3_pathogen_grounding(self) -> None:
        ml_ctx = MLPredictionContext(crop="Corn", predicted_disease="Turcicum Leaf Blight", confidence=0.85)
        evidence = [
            {
                "candidate_id": "cand_corn_1",
                "source": "pop-cereals.pdf",
                "document_id": "doc_corn_1",
                "page": 20,
                "content": "Turcicum leaf blight in maize is caused by the fungal pathogen Exserohilum turcicum.",
                "source_type": ["vector"],
            }
        ]
        ctx = _build_context(evidence)

        res = self.generator.generate(ml_ctx, ctx, user_query="What pathogen causes turcicum leaf blight?")
        self.assertEqual(res.crop, "Corn")
        self.assertEqual(res.predicted_disease, "Turcicum Leaf Blight")
        self.assertIsNotNone(res.cause)
        self.assertIn("exserohilum turcicum", res.cause.lower())

    # 6. Real Gemini Scenario 4: Soil agronomic grounding (no hallucinated disease)
    def test_06_scenario_4_soil_grounding(self) -> None:
        ml_ctx = MLPredictionContext(crop="Tomato", predicted_disease=None, confidence=None)
        evidence = [
            {
                "candidate_id": "cand_soil_1",
                "source": "soil_guide.pdf",
                "document_id": "doc_soil_1",
                "page": 5,
                "content": "Tomato cultivation requires well-drained sandy loam soil with pH 6.0 to 6.8 and rich organic matter.",
                "source_type": ["bm25"],
            }
        ]
        ctx = _build_context(evidence)

        res = self.generator.generate(ml_ctx, ctx, user_query="What soil is best for tomato?")
        self.assertEqual(res.crop, "Tomato")
        self.assertIsNone(res.predicted_disease)
        # Should NOT introduce any disease symptoms or treatments
        self.assertEqual(res.symptoms, [])
        self.assertEqual(res.treatment, [])
        self.assertTrue(len(res.crop_management) > 0)

    # 7. Real Gemini Scenario 5: Mandatory negative evidence test (Wheat Stripe Rust)
    def test_07_scenario_5_negative_evidence_zero_hallucination(self) -> None:
        ml_ctx = MLPredictionContext(crop="Wheat", predicted_disease="Stripe Rust", confidence=0.75)
        ctx = _build_context(evidence_items=[], insufficient=True)

        res = self.generator.generate(ml_ctx, ctx, user_query="How to cure stripe rust on wheat?")

        # Crucial zero-hallucination verification
        self.assertEqual(res.crop, "Wheat")
        self.assertEqual(res.symptoms, [])
        self.assertIsNone(res.cause)
        self.assertEqual(res.treatment, [])
        self.assertEqual(res.prevention, [])
        self.assertEqual(res.crop_management, [])
        self.assertEqual(res.evidence, [])
        self.assertTrue(
            any(w in res.uncertainty.lower() for w in ("insufficient", "unverified", "no verified", "unavailable")),
            f"Expected explicit uncertainty, got: {res.uncertainty}",
        )

    # 8. Fabrication rejection (dosage protection)
    def test_08_dosage_fabrication_protection(self) -> None:
        evidence = [
            {
                "candidate_id": "cand_dose_1",
                "source": "pop-vegetable.pdf",
                "document_id": "doc_veg_99",
                "page": 10,
                "content": "Early blight is managed by spraying Mancozeb.",
                "source_type": ["vector"],
            }
        ]
        ctx = _build_context(evidence)

        fabricated_json = json.dumps({
            "crop": "Tomato",
            "predicted_disease": "Early Blight",
            "confidence": 0.88,
            "alternative_predictions": [],
            "explanation": "Early blight",
            "symptoms": [],
            "cause": None,
            "why_it_may_occur": "",
            "treatment": [
                {
                    "treatment": "Spray Mancozeb",
                    "chemical": "Mancozeb",
                    "dosage": "2 g/L",  # Fabricated dosage not in evidence!
                    "source": "pop-vegetable.pdf",
                }
            ],
            "prevention": [],
            "crop_management": [],
            "uncertainty": "Grounded",
            "evidence": [],
        })

        is_valid, errors, _ = self.validator.validate(
            raw_response=fabricated_json,
            verified_context=ctx,
            ml_prediction={"crop": "Tomato", "predicted_disease": "Early Blight", "confidence": 0.88},
        )
        self.assertFalse(is_valid)
        self.assertTrue(any("specific dosage '2 g/l'" in e.lower() for e in errors))

    # 9. Low confidence test (confidence 0.35)
    def test_09_low_confidence_prediction(self) -> None:
        low_ml = MLPredictionContext(crop="Tomato", predicted_disease="Early Blight", confidence=0.35)
        evidence = [
            {
                "candidate_id": "cand_low_1",
                "source": "pop-vegetable.pdf",
                "document_id": "doc_veg_100",
                "page": 10,
                "content": "Early blight on tomato caused by Alternaria solani.",
                "source_type": ["vector"],
            }
        ]
        ctx = _build_context(evidence)

        res = self.generator.generate(low_ml, ctx, user_query="What disease is on my tomato?")
        self.assertEqual(res.confidence, 0.35)
        combined_text = (res.uncertainty + " " + res.explanation).lower()
        self.assertTrue(
            any(w in combined_text for w in ("low confidence", "prediction", "uncertain", "not confirmed", "unconfirmed")),
            f"Expected low confidence advisory caveat, got: {res.uncertainty}",
        )

    # 10. Conflict preservation test
    def test_10_conflict_preservation(self) -> None:
        evidence = [
            {
                "candidate_id": "cand_c_1",
                "source": "pop-vegetable.pdf",
                "document_id": "doc_veg_101",
                "page": 10,
                "content": "Early blight treatment recommends Mancozeb spray every 7 days.",
                "source_type": ["vector"],
                "potential_conflict": True,
            },
            {
                "candidate_id": "cand_c_2",
                "source": "pop-vegetable.pdf",
                "document_id": "doc_veg_102",
                "page": 11,
                "content": "Early blight treatment recommends Mancozeb spray every 14 days.",
                "source_type": ["vector"],
                "potential_conflict": True,
            },
        ]
        conflicts = [
            {
                "potential_conflict": True,
                "conflict_type": "treatment_discrepancy",
                "evidence_ids": ["cand_c_1", "cand_c_2"],
                "reason": "Conflicting spray intervals: 7 days vs 14 days.",
            }
        ]
        ctx = _build_context(evidence, conflicts=conflicts)
        ml_ctx = MLPredictionContext(crop="Tomato", predicted_disease="Early Blight", confidence=0.88)

        res = self.generator.generate(ml_ctx, ctx, user_query="How often should I spray?")
        unc = res.uncertainty.lower()
        self.assertTrue(
            any(w in unc for w in ("conflict", "differ", "discrepan", "inconsisten", "varied", "contradict")),
            f"Expected conflict acknowledgment in uncertainty, got: {res.uncertainty}",
        )

    # 11. API failure safety & credential redaction
    def test_11_api_failure_handling(self) -> None:
        failing_provider = GoogleGenAIProvider(api_key="AIzaSyD_TEST_SECRET_KEY_123456789012")
        with patch.object(
            failing_provider._genai.GenerativeModel,
            "generate_content",
            side_effect=RuntimeError("Google Gemini API error 503 Backend Unavailable with key AIzaSyD_TEST_SECRET_KEY_123456789012"),
        ):
            generator = LLMResponseGenerator(provider=failing_provider, validator=self.validator, max_attempts=2)
            ml_ctx = MLPredictionContext(crop="Tomato", predicted_disease="Early Blight", confidence=0.88)
            ctx = _build_context([])

            res = generator.generate(ml_ctx, ctx)
            self.assertEqual(res.validation_status, "fallback")
            self.assertEqual(res.treatment, [])
            # Assert credentials are NEVER exposed in errors dict
            err_str = json.dumps(res.errors)
            self.assertNotIn("AIzaSyD_TEST_SECRET_KEY_123456789012", err_str)
            self.assertIn("[REDACTED_API_KEY]", err_str)

    # 12. Timeout safety
    def test_12_timeout_handling(self) -> None:
        timeout_provider = GoogleGenAIProvider(api_key=self.api_key, timeout=1)
        with patch.object(
            timeout_provider._genai.GenerativeModel,
            "generate_content",
            side_effect=TimeoutError("Request timed out"),
        ):
            generator = LLMResponseGenerator(provider=timeout_provider, validator=self.validator, max_attempts=2)
            ml_ctx = MLPredictionContext(crop="Tomato", predicted_disease="Early Blight", confidence=0.88)
            ctx = _build_context([])

            res = generator.generate(ml_ctx, ctx)
            self.assertEqual(res.validation_status, "fallback")
            self.assertIn("timeout", str(res.errors.get("validation_errors", "")).lower())

    # 13. Invalid JSON bounded retries
    def test_13_invalid_json_bounded_retries(self) -> None:
        mock_invalid = MockLLMProvider(custom_response="This is plain text, not JSON.")
        generator = LLMResponseGenerator(provider=mock_invalid, validator=self.validator, max_attempts=2)
        ml_ctx = MLPredictionContext(crop="Tomato", predicted_disease="Early Blight", confidence=0.88)
        ctx = _build_context([])

        res = generator.generate(ml_ctx, ctx)
        self.assertEqual(res.validation_status, "fallback")
        self.assertEqual(mock_invalid.call_count, 2)

    # 14. Preserve MockLLMProvider
    def test_14_mock_provider_preserved(self) -> None:
        mock = MockLLMProvider()
        ml_ctx = MLPredictionContext(crop="Tomato", predicted_disease="Early Blight", confidence=0.88)
        evidence = [
            {
                "candidate_id": "cand_m_1",
                "source": "pop-vegetable.pdf",
                "document_id": "doc_veg_1",
                "page": 1,
                "content": "Tomato early blight caused by Alternaria solani. Spray Mancozeb.",
                "source_type": ["vector"],
            }
        ]
        ctx = _build_context(evidence)
        prompt = build_synthesis_prompt(ml_ctx, ctx)
        resp = mock.generate(prompt=prompt)
        self.assertIsInstance(resp, str)
        data = json.loads(resp)
        self.assertEqual(data["crop"], "Tomato")
        self.assertEqual(data["predicted_disease"], "Early Blight")


if __name__ == "__main__":
    unittest.main()
