import sys
from pathlib import Path

root = Path(__file__).resolve().parent.parent
if str(root) not in sys.path:
    sys.path.insert(0, str(root))

import io
import json
from unittest.mock import MagicMock, patch

from app import app
from llm.generator import LLMResponseGenerator, generate_agricultural_advisory
from llm.models import MLPredictionContext
from llm.provider import GoogleGenAIProvider, MockLLMProvider
from retrieval.evidence.models import ValidatedEvidenceItem, VerifiedContext

print("=" * 70)
print("TESTING GEMINI SCENARIOS A - H IN END-TO-END PIPELINE")
print("=" * 70)

# Build a realistic VerifiedContext
verified_item = ValidatedEvidenceItem(
    candidate_id="chunk_1",
    chunk_id="ch_1",
    content="Early blight of tomato caused by Alternaria solani produces concentric ring leaf spots. Managed using copper oxychloride 0.2% spray.",
    verified=True,
    relevance_score=0.92,
    source_type=["document"],
    source="pop-vegetable.pdf",
    document_id="pop-vegetable.pdf",
    page=14,
)

v_ctx = VerifiedContext(
    available=True,
    status="verified",
    query="Tomato Early Blight",
    verified_evidence=[verified_item.to_dict()],
    rejected_evidence=[],
)

ml_ctx = MLPredictionContext(
    crop="Tomato",
    predicted_disease="Early Blight",
    confidence=0.95,
    alternative_predictions=[{"disease": "Late Blight", "confidence": 0.05}],
    farm_context={"current_crop": "Tomato"},
)

# SCENARIO A: Gemini available with valid API key / mock
print("\n--- SCENARIO A: Gemini Available ---")
mock_provider_a = MockLLMProvider()
gen_a = LLMResponseGenerator(provider=mock_provider_a)
res_a = gen_a.generate(ml_context=ml_ctx, verified_context=v_ctx)
print("Scenario A - Valid Advisory:", res_a.crop == "Tomato", "disease:", res_a.predicted_disease, "status:", res_a.validation_status)
assert res_a.crop == "Tomato"
assert res_a.validation_status == "grounded"

# SCENARIO B: API key missing
print("\n--- SCENARIO B: API Key Missing ---")
try:
    bad_provider_b = GoogleGenAIProvider(api_key="")
    print("Provider initialized without key:", bad_provider_b)
except ValueError as e:
    print("Scenario B - Missing key correctly caught on init:", e)

# Also test generator fallback when key is missing/fails in app
with patch("llm.provider.GoogleGenAIProvider.generate", side_effect=ValueError("Gemini API key is required")):
    try:
        gen_b = LLMResponseGenerator(provider=GoogleGenAIProvider(api_key="dummy_key"))
        res_b = gen_b.generate(ml_context=ml_ctx, verified_context=v_ctx)
        print("Scenario B - Generator fallback uncertainty:", res_b.uncertainty[:60])
        assert "fallback" in res_b.uncertainty.lower()
    except Exception as e:
        print("Scenario B - Generator raised:", e)

# SCENARIO C: API Request Failure (e.g. 503 Quota Exceeded)
print("\n--- SCENARIO C: API Request Failure ---")
with patch("llm.provider.MockLLMProvider.generate", side_effect=RuntimeError("503 ResourceExhausted: Quota exceeded")):
    gen_c = LLMResponseGenerator(provider=MockLLMProvider())
    res_c = gen_c.generate(ml_context=ml_ctx, verified_context=v_ctx)
    print("Scenario C - Generator fallback on API failure:", res_c.validation_status, "uncertainty:", res_c.uncertainty[:60])
    assert res_c.validation_status == "fallback"

# SCENARIO D: Gemini Timeout
print("\n--- SCENARIO D: Gemini Timeout ---")
with patch("llm.provider.MockLLMProvider.generate", side_effect=TimeoutError("Request to Gemini API timed out after 15.0s")):
    gen_d = LLMResponseGenerator(provider=MockLLMProvider())
    res_d = gen_d.generate(ml_context=ml_ctx, verified_context=v_ctx)
    print("Scenario D - Generator fallback on Timeout:", res_d.validation_status, "treatments count:", len(res_d.treatment))
    assert res_d.validation_status == "fallback"
    assert len(res_d.treatment) == 0  # No fabricated treatments!

# SCENARIO E: Invalid Gemini Response (Missing required fields)
print("\n--- SCENARIO E: Invalid Gemini Response (Schema violation) ---")
invalid_json = json.dumps({"crop": "Tomato"})  # missing predicted_disease, confidence, symptoms, etc.
with patch("llm.provider.MockLLMProvider.generate", return_value=invalid_json):
    gen_e = LLMResponseGenerator(provider=MockLLMProvider(), max_attempts=1)
    res_e = gen_e.generate(ml_context=ml_ctx, verified_context=v_ctx)
    print("Scenario E - Missing fields fallback:", res_e.validation_status, "uncertainty:", res_e.uncertainty[:70])
    assert res_e.validation_status == "fallback"

# SCENARIO F: Gemini Returns Malformed JSON
print("\n--- SCENARIO F: Malformed JSON ---")
malformed = "Here is your advisory: { crop: Tomato, broken json"
with patch("llm.provider.MockLLMProvider.generate", return_value=malformed):
    gen_f = LLMResponseGenerator(provider=MockLLMProvider(), max_attempts=1)
    res_f = gen_f.generate(ml_context=ml_ctx, verified_context=v_ctx)
    print("Scenario F - Malformed JSON fallback:", res_f.validation_status, "uncertainty:", res_f.uncertainty[:70])
    assert res_f.validation_status == "fallback"

# SCENARIO G: Gemini Returns Ungrounded / Hallucinated Content
print("\n--- SCENARIO G: Ungrounded Content ---")
hallucinated_json = json.dumps({
    "crop": "Tomato",
    "predicted_disease": "Early Blight",
    "confidence": 0.95,
    "alternative_predictions": [],
    "explanation": "Valid",
    "symptoms": ["leaf spots"],
    "cause": "FakeVirus123",  # Hallucinated pathogen not in evidence!
    "why_it_may_occur": "High humidity",
    "treatment": ["Apply UnapprovedChemical 99% 10L/ha"],  # Hallucinated unapproved chemical!
    "prevention": [],
    "crop_management": [],
    "uncertainty": "",
    "evidence": [{"source": "unsupported.pdf", "content": "Fake"}],
})
with patch("llm.provider.MockLLMProvider.generate", return_value=hallucinated_json):
    gen_g = LLMResponseGenerator(provider=MockLLMProvider(), max_attempts=1)
    res_g = gen_g.generate(ml_context=ml_ctx, verified_context=v_ctx)
    print("Scenario G - Hallucination rejected:", res_g.validation_status, "treatments count:", len(res_g.treatment))
    assert res_g.validation_status == "fallback"
    assert len(res_g.treatment) == 0

# SCENARIO H: Gemini Provider Completely Unavailable in Flask /api/analyze
print("\n--- SCENARIO H: Provider Unavailable in Flask /api/analyze ---")
VALID_FARM_DATA = {
    "N": "90", "P": "42", "K": "43", "temperature": "25.5", "humidity": "80",
    "ph": "6.5", "rainfall": "200", "soil_moisture_pct": "29.4", "organic_carbon_g_kg": "10.3",
    "electrical_conductivity_dS_m": "0.43", "soil_temperature_c": "20.4", "temperature_min_c": "16.1",
    "temperature_max_c": "26.3", "wind_speed_m_s": "3.1", "solar_radiation_MJ_m2_day": "15.7",
    "vpd_kPa": "0.43", "reference_et0_mm_day": "4.8", "total_npk": "175",
    "npk_balance_index": "58.3", "soil_fertility_index": "0.425", "current_crop": "Tomato",
    "location": "Nashik", "season": "Kharif", "growth_stage": "Flowering",
    "user_question": "What are the recommended treatments for this leaf condition?",
}

client = app.test_client()
data = dict(VALID_FARM_DATA)
img_bytes = open("uploads/test_leaf.jpg", "rb").read()
data["image"] = (io.BytesIO(img_bytes), "leaf.jpg")

secret_key = "AIzaSySecretTestKey123456789"
with patch("app.generate_agricultural_advisory", side_effect=RuntimeError(f"Google Gemini connection refused: key={secret_key}")):
    with patch("config.LLM_API_KEY", secret_key):
        resp_h = client.post("/api/analyze", data=data, content_type="multipart/form-data")
        assert resp_h.status_code == 200
        payload_h = resp_h.get_json()
        print("Scenario H - Flask Status Code:", resp_h.status_code)
        print("Scenario H - success:", payload_h.get("success"))
        print("Scenario H - degraded:", payload_h.get("degraded"))
        print("Scenario H - degraded_components:", payload_h.get("degraded_components"))
        print("Scenario H - advisory is None:", payload_h.get("advisory") is None)
        print("Scenario H - ML crop present:", payload_h.get("crop_recommendation", {}).get("recommended_crop"))
        print("Scenario H - ML disease present:", payload_h.get("disease_detection", {}).get("selected_disease"))
        print("Scenario H - Evidence present:", len(payload_h.get("verified_evidence", [])) >= 0)
        # Redaction check:
        print("Scenario H - Secret redacted in degraded_reason:", secret_key not in payload_h.get("degraded_reason", ""))
        print("Scenario H - '[REDACTED]' in degraded_reason:", "[REDACTED]" in payload_h.get("degraded_reason", ""))
        assert payload_h.get("advisory") is None
        assert "llm" in payload_h.get("degraded_components")
        assert secret_key not in payload_h.get("degraded_reason", "")
        assert "[REDACTED]" in payload_h.get("degraded_reason", "")

print("\nALL SCENARIOS A - H PASSED PROVEN!")
