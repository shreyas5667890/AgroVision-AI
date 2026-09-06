"""
Comprehensive Unit and Integration Tests for Phase 10:
LLM Evidence Synthesis and Structured Response Generation Layer.

Tests cover:
1. Mock provider initialization and deterministic output
2. Provider fallback to Mock when API key is missing
3. ResponseValidator schema compliance with valid input
4. ResponseValidator schema failure on missing required keys
5. ResponseValidator confidence bounds checking [0.0, 1.0]
6. ResponseValidator catches hallucinated chemical not in evidence
7. ResponseValidator passes verified chemical present in evidence
8. Insufficient evidence forces empty treatments and symptoms
9. Insufficient evidence passes when safely reporting uncertainty
10. Preserved conflict detection requires conflict reporting in uncertainty
11. Citation mapping integrity flags fake or unmapped citations
12. Separation of ML model confidence and evidence validity
13. Generator bounded retry on validation failure with error feedback
14. Generator fallback response when retry attempts exhausted
15. Synthesis prompt construction with all closed-world sections
16. End-to-end AgriculturalAdvisoryService generation flow
"""

from __future__ import annotations

import json
import unittest
from unittest.mock import MagicMock, patch

from llm.advisory_service import AgriculturalAdvisoryService
from llm.generator import LLMResponseGenerator
from llm.models import MLPredictionContext, StructuredAgriculturalResponse, TreatmentItem
from llm.prompts import SYSTEM_PROMPT, build_synthesis_prompt
from llm.provider import BaseLLMProvider, GoogleGenAIProvider, MockLLMProvider, get_llm_provider
from llm.response_validator import ResponseValidator


def _build_sample_verified_context(
    status: str = "verified",
    has_conflict: bool = False,
    empty_evidence: bool = False,
) -> dict:
    """Helper to build test VerifiedContext dictionaries."""
    if empty_evidence:
        return {
            "status": "insufficient_evidence",
            "verified_evidence": [],
            "rejected_evidence": [],
            "conflicts": [],
            "validation_summary": {
                "total_candidates": 0,
                "verified_count": 0,
                "rejected_count": 0,
                "conflict_count": 0,
            },
        }

    evidence = [
        {
            "candidate_id": "cand_1",
            "source": "pop-vegetable.pdf",
            "document_id": "doc_69b1fe431995422c",
            "page": 33,
            "content": "Tomato Early Blight caused by Alternaria solani. Spray Mancozeb 75 WP at 2.5 g/L.",
            "source_type": ["vector", "bm25"],
            "potential_conflict": has_conflict,
        },
        {
            "candidate_id": "cand_2",
            "source": "pop-vegetable.pdf",
            "document_id": "doc_69b1fe431995422c",
            "page": 34,
            "content": "Symptoms include dark brown spots with concentric target-like rings on foliage.",
            "source_type": ["graph"],
            "potential_conflict": False,
        },
    ]

    conflicts = []
    if has_conflict:
        conflicts.append({
            "potential_conflict": True,
            "conflict_type": "treatment_discrepancy",
            "evidence_ids": ["cand_1", "cand_2"],
            "reason": "Conflicting spray intervals: 7 days vs 14 days.",
            "details": {},
        })

    return {
        "status": status,
        "verified_evidence": evidence,
        "rejected_evidence": [],
        "conflicts": conflicts,
        "validation_summary": {
            "total_candidates": 2,
            "verified_count": 2,
            "rejected_count": 0,
            "conflict_count": len(conflicts),
        },
    }


class TestLLMGenerationPhase10(unittest.TestCase):
    """Test suite for LLM Evidence Synthesis and Structured Response Generation."""

    def setUp(self) -> None:
        self.validator = ResponseValidator()
        self.verified_ctx = _build_sample_verified_context()
        self.ml_ctx = MLPredictionContext(
            crop="Tomato",
            predicted_disease="Early Blight",
            confidence=0.88,
            alternative_predictions=[{"disease": "Late Blight", "confidence": 0.10}],
            farm_context={"soil": "Clay Loam", "weather": "Humid"},
        )

    # 1. Provider initialization
    def test_provider_initialization_mock(self) -> None:
        provider = MockLLMProvider()
        self.assertEqual(provider.call_count, 0)
        prompt = build_synthesis_prompt(self.ml_ctx, self.verified_ctx)
        resp = provider.generate(prompt, system_prompt=SYSTEM_PROMPT)
        self.assertEqual(provider.call_count, 1)
        data = json.loads(resp)
        self.assertEqual(data["crop"], "Tomato")
        self.assertEqual(data["predicted_disease"], "Early Blight")

    # 2. Provider fallback
    def test_provider_fallback_when_key_missing(self) -> None:
        provider = get_llm_provider(provider_name="google", api_key="")
        self.assertIsInstance(provider, MockLLMProvider)

    # 3. Schema validation with valid response
    def test_schema_validation_valid_response(self) -> None:
        mock_provider = MockLLMProvider()
        prompt = build_synthesis_prompt(self.ml_ctx, self.verified_ctx)
        raw_resp = mock_provider.generate(prompt)

        is_valid, errors, data = self.validator.validate(
            raw_response=raw_resp,
            verified_context=self.verified_ctx,
            ml_prediction=self.ml_ctx.to_dict(),
        )
        self.assertTrue(is_valid, f"Expected valid response, got errors: {errors}")
        self.assertEqual(len(errors), 0)
        self.assertIsNotNone(data)
        self.assertEqual(data["crop"], "Tomato")

    # 4. Schema validation failure on missing keys
    def test_schema_validation_missing_keys(self) -> None:
        incomplete_json = json.dumps({
            "crop": "Tomato",
            # missing predicted_disease, confidence, symptoms, treatment, uncertainty, etc.
        })
        is_valid, errors, data = self.validator.validate(
            raw_response=incomplete_json,
            verified_context=self.verified_ctx,
        )
        self.assertFalse(is_valid)
        self.assertTrue(any("Missing required key 'treatment'" in e for e in errors))
        self.assertTrue(any("Missing required key 'uncertainty'" in e for e in errors))

    # 5. Confidence bounds validation
    def test_confidence_bounds_validation(self) -> None:
        bad_conf_json = json.dumps({
            "crop": "Tomato",
            "predicted_disease": "Early Blight",
            "confidence": 1.45,  # Out of bounds (> 1.0)
            "alternative_predictions": [],
            "explanation": "Test",
            "symptoms": ["Spots"],
            "cause": "Alternaria solani",
            "why_it_may_occur": None,
            "treatment": [],
            "prevention": [],
            "crop_management": [],
            "uncertainty": "Test uncertainty",
            "evidence": [],
        })
        is_valid, errors, _ = self.validator.validate(
            raw_response=bad_conf_json,
            verified_context=self.verified_ctx,
        )
        self.assertFalse(is_valid)
        self.assertTrue(any("Bounds error: 'confidence'" in e for e in errors))

    # 6. Grounding check catches hallucinated chemical
    def test_grounding_catches_hallucinated_chemical(self) -> None:
        hallucinated_json = json.dumps({
            "crop": "Tomato",
            "predicted_disease": "Early Blight",
            "confidence": 0.88,
            "alternative_predictions": [],
            "explanation": "Test",
            "symptoms": ["Concentric rings"],
            "cause": "Alternaria solani",
            "why_it_may_occur": None,
            "treatment": [
                {
                    "treatment": "Spray unverified pesticide",
                    "chemical": "Carbendazim",  # NOT in verified evidence!
                    "dosage": "1.0 g/L",
                    "source": "pop-vegetable.pdf",
                }
            ],
            "prevention": [],
            "crop_management": [],
            "uncertainty": "Test",
            "evidence": [],
        })
        is_valid, errors, _ = self.validator.validate(
            raw_response=hallucinated_json,
            verified_context=self.verified_ctx,
        )
        self.assertFalse(is_valid)
        self.assertTrue(any("Hallucination violation" in e and "Carbendazim" in e for e in errors))

    # 7. Grounding check passes verified chemical
    def test_grounding_passes_grounded_chemical(self) -> None:
        grounded_json = json.dumps({
            "crop": "Tomato",
            "predicted_disease": "Early Blight",
            "confidence": 0.88,
            "alternative_predictions": [],
            "explanation": "Early blight condition",
            "symptoms": ["Concentric rings"],
            "cause": "Alternaria solani",
            "why_it_may_occur": None,
            "treatment": [
                {
                    "treatment": "Protective spray with Mancozeb",
                    "chemical": "Mancozeb",  # In verified evidence!
                    "dosage": "2.5 g/L",
                    "source": "pop-vegetable.pdf (Page 33)",
                }
            ],
            "prevention": ["Rotation"],
            "crop_management": [],
            "uncertainty": "Grounding verified",
            "evidence": [
                {
                    "source": "pop-vegetable.pdf",
                    "document_id": "doc_69b1fe431995422c",
                    "page": 33,
                    "content": "Spray Mancozeb 75 WP at 2.5 g/L.",
                    "source_type": ["vector"],
                }
            ],
        })
        is_valid, errors, _ = self.validator.validate(
            raw_response=grounded_json,
            verified_context=self.verified_ctx,
        )
        self.assertTrue(is_valid, f"Validation failed with errors: {errors}")

    # 8. Insufficient evidence forces empty treatments
    def test_insufficient_evidence_forces_empty_treatments(self) -> None:
        insufficient_ctx = _build_sample_verified_context(empty_evidence=True)
        bad_response = json.dumps({
            "crop": "Rice",
            "predicted_disease": "Brown Spot",
            "confidence": 0.65,
            "alternative_predictions": [],
            "explanation": "Rice brown spot",
            "symptoms": ["Brown oval spots"],
            "cause": "Bipolaris oryzae",
            "why_it_may_occur": None,
            "treatment": [
                {
                    "treatment": "Spray Edifenphos",
                    "chemical": "Edifenphos",
                    "dosage": "1 ml/L",
                    "source": "General Knowledge",
                }
            ],
            "prevention": [],
            "crop_management": [],
            "uncertainty": "No evidence",
            "evidence": [],
        })
        is_valid, errors, _ = self.validator.validate(
            raw_response=bad_response,
            verified_context=insufficient_ctx,
        )
        self.assertFalse(is_valid)
        self.assertTrue(any("insufficient evidence, but 'treatment' contains items" in e for e in errors))

    # 9. Insufficient evidence valid handling
    def test_insufficient_evidence_valid_handling(self) -> None:
        insufficient_ctx = _build_sample_verified_context(empty_evidence=True)
        valid_response = json.dumps({
            "crop": "Rice",
            "predicted_disease": "Brown Spot",
            "confidence": 0.65,
            "alternative_predictions": [],
            "explanation": None,
            "symptoms": [],
            "cause": None,
            "why_it_may_occur": None,
            "treatment": [],
            "prevention": [],
            "crop_management": [],
            "uncertainty": "Insufficient verified evidence was retrieved from the knowledge base for this condition.",
            "evidence": [],
        })
        is_valid, errors, _ = self.validator.validate(
            raw_response=valid_response,
            verified_context=insufficient_ctx,
        )
        self.assertTrue(is_valid, f"Errors: {errors}")

    # 10. Preserved conflict validation
    def test_conflict_preservation_validation(self) -> None:
        conflicted_ctx = _build_sample_verified_context(has_conflict=True)

        # Response that ignores conflict
        ignorant_resp = json.dumps({
            "crop": "Tomato",
            "predicted_disease": "Early Blight",
            "confidence": 0.88,
            "alternative_predictions": [],
            "explanation": "Early blight",
            "symptoms": ["Concentric rings"],
            "cause": "Alternaria solani",
            "why_it_may_occur": None,
            "treatment": [{"treatment": "Spray", "chemical": "Mancozeb", "dosage": None, "source": "doc"}],
            "prevention": [],
            "crop_management": [],
            "uncertainty": "Confirmed diagnosis with high certainty.",  # No conflict mentioned!
            "evidence": [],
        })
        is_valid, errors, _ = self.validator.validate(
            raw_response=ignorant_resp,
            verified_context=conflicted_ctx,
        )
        self.assertFalse(is_valid)
        self.assertTrue(any("Conflict handling violation" in e for e in errors))

        # Response that correctly preserves conflict
        aware_resp = json.dumps({
            "crop": "Tomato",
            "predicted_disease": "Early Blight",
            "confidence": 0.88,
            "alternative_predictions": [],
            "explanation": "Early blight",
            "symptoms": ["Concentric rings"],
            "cause": "Alternaria solani",
            "why_it_may_occur": None,
            "treatment": [{"treatment": "Spray", "chemical": "Mancozeb", "dosage": None, "source": "doc"}],
            "prevention": [],
            "crop_management": [],
            "uncertainty": "Conflicting recommendations were detected among retrieved sources regarding spray interval.",
            "evidence": [],
        })
        is_valid, errors, _ = self.validator.validate(
            raw_response=aware_resp,
            verified_context=conflicted_ctx,
        )
        self.assertTrue(is_valid, f"Errors: {errors}")

    # 11. Citation mapping integrity
    def test_citation_mapping_integrity(self) -> None:
        bad_citation_resp = json.dumps({
            "crop": "Tomato",
            "predicted_disease": "Early Blight",
            "confidence": 0.88,
            "alternative_predictions": [],
            "explanation": "Test",
            "symptoms": ["Concentric rings"],
            "cause": "Alternaria solani",
            "why_it_may_occur": None,
            "treatment": [{"treatment": "Mancozeb spray", "chemical": "Mancozeb", "dosage": None, "source": "doc"}],
            "prevention": [],
            "crop_management": [],
            "uncertainty": "Test",
            "evidence": [
                {
                    "source": "fabricated_manual.pdf",
                    "document_id": "doc_unverified_9999",
                    "page": 100,
                    "content": "",
                    "source_type": ["vector"],
                }
            ],
        })
        is_valid, errors, _ = self.validator.validate(
            raw_response=bad_citation_resp,
            verified_context=self.verified_ctx,
        )
        self.assertFalse(is_valid)
        self.assertTrue(any("Citation error" in e for e in errors))

    # 12. Separation of ML confidence vs evidence
    def test_separation_of_ml_confidence_and_evidence(self) -> None:
        resp = StructuredAgriculturalResponse(
            crop="Tomato",
            predicted_disease="Early Blight",
            confidence=0.92,
            validation_status="grounded",
            treatment=[{"treatment": "Mancozeb", "chemical": "Mancozeb", "dosage": None, "source": "doc"}],
        )
        self.assertEqual(resp.confidence, 0.92)
        self.assertEqual(resp.validation_status, "grounded")
        # Confidence must be separate attribute, not mixed with validation status
        self.assertIsInstance(resp.confidence, float)
        self.assertIsInstance(resp.validation_status, str)

    # 13. Bounded retry on validation failure
    def test_generator_bounded_retry_on_validation_failure(self) -> None:
        class FlakyProvider(BaseLLMProvider):
            def __init__(self) -> None:
                self.attempts = 0

            def generate(self, prompt: str, system_prompt: str | None = None) -> str:
                self.attempts += 1
                if self.attempts == 1:
                    # Return hallucinated chemical on first attempt
                    return json.dumps({
                        "crop": "Tomato",
                        "predicted_disease": "Early Blight",
                        "confidence": 0.88,
                        "alternative_predictions": [],
                        "explanation": "Test",
                        "symptoms": ["Concentric rings"],
                        "cause": "Alternaria solani",
                        "why_it_may_occur": None,
                        "treatment": [{"treatment": "Spray", "chemical": "Glyphosate", "dosage": None, "source": "doc"}],
                        "prevention": [],
                        "crop_management": [],
                        "uncertainty": "Test",
                        "evidence": [],
                    })
                # Return grounded response on second attempt
                return json.dumps({
                    "crop": "Tomato",
                    "predicted_disease": "Early Blight",
                    "confidence": 0.88,
                    "alternative_predictions": [],
                    "explanation": "Test",
                    "symptoms": ["Concentric rings"],
                    "cause": "Alternaria solani",
                    "why_it_may_occur": None,
                    "treatment": [{"treatment": "Spray", "chemical": "Mancozeb", "dosage": None, "source": "doc"}],
                    "prevention": [],
                    "crop_management": [],
                    "uncertainty": "Test",
                    "evidence": [],
                })

        provider = FlakyProvider()
        generator = LLMResponseGenerator(provider=provider, validator=self.validator, max_attempts=2)
        result = generator.generate(self.ml_ctx, self.verified_ctx)

        self.assertEqual(provider.attempts, 2)
        self.assertEqual(result.validation_status, "grounded")
        self.assertEqual(result.treatment[0]["chemical"], "Mancozeb")

    # 14. Fallback response on exhausted retries
    def test_generator_fallback_on_exhausted_retries(self) -> None:
        broken_provider = MockLLMProvider(custom_response="INVALID MALFORMED NON-JSON TEXT")
        generator = LLMResponseGenerator(provider=broken_provider, validator=self.validator, max_attempts=2)
        result = generator.generate(self.ml_ctx, self.verified_ctx)

        self.assertEqual(broken_provider.call_count, 2)
        self.assertEqual(result.validation_status, "fallback")
        self.assertEqual(len(result.treatment), 0)
        self.assertTrue("fallback" in result.uncertainty.lower())
        self.assertIn("validation_errors", result.errors)

    # 15. Prompt builder structure
    def test_prompt_builder_structure(self) -> None:
        prompt = build_synthesis_prompt(self.ml_ctx, self.verified_ctx)
        self.assertIn("=== SECTION A: MODEL PREDICTION (NOT CONFIRMED DIAGNOSIS) ===", prompt)
        self.assertIn("=== SECTION B: VERIFIED RETRIEVED EVIDENCE (GROUND TRUTH ONLY) ===", prompt)
        self.assertIn("=== SECTION C: CONFLICTS AND UNCERTAINTIES ===", prompt)
        self.assertIn("=== SECTION D: JSON OUTPUT INSTRUCTIONS ===", prompt)
        self.assertIn("Target Crop: Tomato", prompt)
        self.assertIn("Predicted Disease: Early Blight (Model Confidence: 0.8800)", prompt)
        self.assertIn("pop-vegetable.pdf", prompt)

    # 16. Advisory service end-to-end flow
    def test_advisory_service_end_to_end(self) -> None:
        mock_provider = MockLLMProvider()
        generator = LLMResponseGenerator(provider=mock_provider, validator=self.validator)
        service = AgriculturalAdvisoryService(generator=generator)

        result = service.generate_advisory(
            query="What is the treatment for early blight on tomato?",
            ml_predictions={
                "crop": "Tomato",
                "predicted_disease": "Early Blight",
                "confidence": 0.88,
            },
            verified_context=self.verified_ctx,
        )

        self.assertEqual(result["crop"], "Tomato")
        self.assertEqual(result["predicted_disease"], "Early Blight")
        self.assertEqual(result["validation_status"], "grounded")
        self.assertIn("metadata", result)
        self.assertEqual(result["metadata"]["evidence_status"], "verified")
        self.assertGreater(result["metadata"]["total_latency_ms"], 0)


if __name__ == "__main__":
    unittest.main()
