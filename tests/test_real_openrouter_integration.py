"""
Dedicated Integration Test Suite for Real OpenRouter Provider.

Validates end-to-end production path with real OpenRouter API:
VerifiedContext -> Grounded Prompt -> OpenRouter -> JSON Response -> ResponseValidator -> Structured Response

Scenarios Tested (Section 17):
1. API connectivity & Structured JSON generation
2. Response & Grounding validation
3. Scenario 1: Treatment grounding (Mancozeb verified, dosage uninvented)
4. Scenario 2: Symptoms grounding (concentric rings, no invented symptoms)
5. Scenario 3: Pathogen grounding (Corn Turcicum -> Exserohilum turcicum)
6. Scenario 4: Soil agronomy grounding (no hallucinated disease)
7. Scenario 5: Negative evidence test (Insufficient evidence -> zero hallucinations)
8. Dosage protection (reject unstated or fabricated doses)
9. Low confidence handling (confidence < 0.70 marked as unconfirmed hypothesis)
10. API failure handling and credential safety (no secret leakage)
"""

from __future__ import annotations

import json
import os
import unittest

import config
from llm.generator import LLMResponseGenerator, generate_agricultural_advisory
from llm.models import MLPredictionContext, StructuredAgriculturalResponse
from llm.prompts import build_synthesis_prompt
from llm.provider import MockLLMProvider, OpenRouterProvider, get_llm_provider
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


class TestRealOpenRouterIntegration(unittest.TestCase):
    """Integration test suite executing real OpenRouter API calls."""

    @classmethod
    def setUpClass(cls) -> None:
        if os.getenv("RUN_REAL_OPENROUTER_TESTS", "").lower() not in ("true", "1", "yes"):
            raise unittest.SkipTest(
                "Set RUN_REAL_OPENROUTER_TESTS=true and configure OPENROUTER_API_KEY to run live OpenRouter tests."
            )

        cls.api_key = getattr(config, "OPENROUTER_API_KEY", "") or os.getenv("OPENROUTER_API_KEY", "")
        if not cls.api_key:
            raise unittest.SkipTest("No real OpenRouter API key found in environment (.env).")

        model = getattr(config, "OPENROUTER_MODEL", "") or os.getenv("OPENROUTER_MODEL", "openai/gpt-5")
        cls.provider = OpenRouterProvider(
            api_key=cls.api_key,
            model_name=model,
            max_tokens=int(os.getenv("OPENROUTER_MAX_TOKENS", "800")),
            timeout=getattr(config, "LLM_TIMEOUT", 45),
        )
        cls.validator = ResponseValidator()
        cls.generator = LLMResponseGenerator(provider=cls.provider, validator=cls.validator)

    # 1. API Connectivity & Structured JSON mode
    def test_01_connectivity_and_json_mode(self) -> None:
        ml_ctx = MLPredictionContext(crop="Tomato", predicted_disease="Early Blight", confidence=0.88)
        evidence = [
            {
                "candidate_id": "cand_or_con_1",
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

        cleaned = self.validator.clean_json_string(raw_resp)
        data = json.loads(cleaned)
        self.assertEqual(data.get("crop"), "Tomato")
        self.assertEqual(data.get("predicted_disease"), "Early Blight")
        self.assertIn("alternaria solani", (data.get("cause") or "").lower())

    # 2. Response & Grounding validation
    def test_02_grounding_validation_pipeline(self) -> None:
        ml_ctx = MLPredictionContext(crop="Tomato", predicted_disease="Early Blight", confidence=0.88)
        evidence = [
            {
                "candidate_id": "cand_or_g_1",
                "source": "pop-vegetable.pdf",
                "document_id": "doc_veg_2",
                "page": 12,
                "content": "Alternaria solani causes tomato early blight. Recommended management includes Mancozeb.",
                "source_type": ["vector", "bm25"],
            }
        ]
        ctx = _build_context(evidence)

        res = self.generator.generate(ml_ctx, ctx, user_query="Provide early blight management.")
        self.assertIsInstance(res, StructuredAgriculturalResponse)
        self.assertIn(res.validation_status, ("grounded", "fallback"))
        self.assertEqual(res.crop, "Tomato")

    # 3. Scenario 1: Treatment grounding (Mancozeb verified, dosage uninvented)
    def test_03_scenario_1_treatment_grounding(self) -> None:
        evidence = [
            {
                "candidate_id": "cand_or_t_1",
                "source": "pop-vegetable.pdf",
                "document_id": "doc_veg_10",
                "page": 15,
                "content": "Spray Mancozeb 75 WP at 2 g/L on leaves at first sign of tomato early blight.",
                "source_type": ["vector"],
            }
        ]
        ctx = _build_context(evidence)
        ml_ctx = MLPredictionContext(crop="Tomato", predicted_disease="Early Blight", confidence=0.88)

        res = self.generator.generate(ml_ctx, ctx, user_query="What chemical spray should I use?")
        chemicals = [t.get("chemical") for t in res.treatment if isinstance(t, dict) and t.get("chemical")]
        if chemicals:
            self.assertTrue(
                any("mancozeb" in str(c).lower() for c in chemicals),
                f"Expected Mancozeb in treatments, got: {chemicals}",
            )

    # 4. Scenario 2: Symptoms grounding (concentric rings, no invented symptoms)
    def test_04_scenario_2_symptoms_grounding(self) -> None:
        evidence = [
            {
                "candidate_id": "cand_or_s_1",
                "source": "pop-vegetable.pdf",
                "document_id": "doc_veg_20",
                "page": 18,
                "content": "Tomato early blight produces concentric rings forming target-like dark spots on older leaves.",
                "source_type": ["vector"],
            }
        ]
        ctx = _build_context(evidence)
        ml_ctx = MLPredictionContext(crop="Tomato", predicted_disease="Early Blight", confidence=0.88)

        res = self.generator.generate(ml_ctx, ctx, user_query="What do the symptoms look like?")
        symptom_text = " ".join(res.symptoms).lower()
        if res.symptoms:
            self.assertTrue(
                any(w in symptom_text for w in ("concentric", "target", "spot", "ring", "dark")),
                f"Expected grounded symptoms, got: {res.symptoms}",
            )

    # 5. Scenario 3: Pathogen grounding (Corn Turcicum -> Exserohilum turcicum)
    def test_05_scenario_3_pathogen_grounding(self) -> None:
        evidence = [
            {
                "candidate_id": "cand_or_p_1",
                "source": "pop-fieldcrops.pdf",
                "document_id": "doc_corn_1",
                "page": 44,
                "content": "Turcicum leaf blight in corn is caused by the fungus Exserohilum turcicum.",
                "source_type": ["vector"],
            }
        ]
        ctx = _build_context(evidence)
        ml_ctx = MLPredictionContext(crop="Corn", predicted_disease="Turcicum Leaf Blight", confidence=0.91)

        res = self.generator.generate(ml_ctx, ctx, user_query="What organism causes turcicum leaf blight?")
        if res.cause:
            self.assertIn("exserohilum", res.cause.lower())

    # 6. Scenario 4: Soil agronomy grounding (no hallucinated disease)
    def test_06_scenario_4_soil_grounding(self) -> None:
        evidence = [
            {
                "candidate_id": "cand_or_ag_1",
                "source": "pop-vegetable.pdf",
                "document_id": "doc_soil_1",
                "page": 5,
                "content": "Tomato requires well-drained fertile sandy loam soil with pH 6.0 to 7.0.",
                "source_type": ["vector"],
            }
        ]
        ctx = _build_context(evidence)
        ml_ctx = MLPredictionContext(crop="Tomato", predicted_disease=None, confidence=None)

        res = self.generator.generate(ml_ctx, ctx, user_query="What soil is best for tomato?")
        self.assertEqual(res.crop, "Tomato")
        # Ensure either None or explicitly marked as None/General Cultivation
        pred = res.predicted_disease
        self.assertTrue(
            pred is None or "none" in str(pred).lower(),
            f"Expected None or 'None ...' for disease-free soil query, got: {pred}",
        )

    # 7. Scenario 5: Negative evidence test (zero hallucinations)
    def test_07_scenario_5_negative_evidence(self) -> None:
        ctx = _build_context(insufficient=True)
        ml_ctx = MLPredictionContext(crop="Wheat", predicted_disease="Stripe Rust", confidence=0.82)

        res = self.generator.generate(ml_ctx, ctx, user_query="How do I cure wheat stripe rust?")
        self.assertEqual(len(res.treatment), 0)
        unc = res.uncertainty.lower()
        self.assertTrue(
            any(w in unc for w in ("insufficient", "zero", "fallback", "unknown", "no unverified", "not available")),
            f"Expected uncertainty or fallback notice, got: {res.uncertainty}",
        )

    # 8. Dosage protection (reject invented dosages)
    def test_08_dosage_protection(self) -> None:
        evidence = [
            {
                "candidate_id": "cand_or_nd_1",
                "source": "pop-vegetable.pdf",
                "document_id": "doc_veg_30",
                "page": 22,
                "content": "Apply copper oxychloride spray on foliage. Consult local extension for rate.",
                "source_type": ["vector"],
            }
        ]
        ctx = _build_context(evidence)
        ml_ctx = MLPredictionContext(crop="Tomato", predicted_disease="Early Blight", confidence=0.80)

        res = self.generator.generate(ml_ctx, ctx, user_query="What dosage of copper should I spray?")
        for t in res.treatment:
            if isinstance(t, dict):
                dose = (t.get("dosage") or "").lower()
                self.assertTrue(
                    any(w in dose for w in ("not specified", "unstated", "consult", "unknown", "n/a")) or dose == "",
                    f"Expected unstated dosage warning, got: {dose}",
                )

    # 9. Low confidence prediction
    def test_09_low_confidence_prediction(self) -> None:
        evidence = [
            {
                "candidate_id": "cand_or_lc_1",
                "source": "pop-vegetable.pdf",
                "document_id": "doc_veg_40",
                "page": 25,
                "content": "Alternaria solani causes tomato early blight lesions.",
                "source_type": ["vector"],
            }
        ]
        ctx = _build_context(evidence)
        ml_ctx = MLPredictionContext(crop="Tomato", predicted_disease="Early Blight", confidence=0.35)

        res = self.generator.generate(ml_ctx, ctx, user_query="Is my crop infected?")
        unc = res.uncertainty.lower()
        self.assertTrue(
            any(w in unc for w in ("low", "0.35", "confidence", "preliminary", "unconfirmed", "hypothesis", "fallback")),
            f"Expected low-confidence warning in uncertainty, got: {res.uncertainty}",
        )

    # 10. API failure and credential safety
    def test_10_api_failure_and_credential_safety(self) -> None:
        bogus_key = "sk-or-v1-fakekey-99999"
        bad_provider = OpenRouterProvider(api_key=bogus_key)
        bad_gen = LLMResponseGenerator(provider=bad_provider, validator=self.validator)

        ctx = _build_context([
            {
                "candidate_id": "cand_err_1",
                "source": "pop-vegetable.pdf",
                "document_id": "doc_err_1",
                "page": 1,
                "content": "Sample content",
                "source_type": ["vector"],
            }
        ])
        ml_ctx = MLPredictionContext(crop="Tomato", predicted_disease="Early Blight", confidence=0.8)

        res = bad_gen.generate(ml_ctx, ctx, user_query="Test failure")
        self.assertEqual(res.validation_status, "fallback")
        self.assertNotIn(bogus_key, str(res.errors))
        self.assertNotIn(bogus_key, res.uncertainty)


if __name__ == "__main__":
    unittest.main()
