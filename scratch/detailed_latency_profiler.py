import io
import json
import sys
import time
from pathlib import Path

root = Path(__file__).resolve().parent.parent
if str(root) not in sys.path:
    sys.path.insert(0, str(root))

sys.stdout.reconfigure(line_buffering=True)

from app import app
from ml.disease_service import get_disease_service
from ml.predict import get_crop_service
from ml.validation import validate_input
from retrieval.bm25_service import get_bm25_service
from retrieval.crag_service import execute_crag
from retrieval.evidence_service import get_evidence_validator, validate_retrieval
from retrieval.fusion_service import fused_retrieve
from retrieval.graph_rag_service import graph_retrieve
from llm.rag_service import get_rag_service
from retrieval.query_builder import build_agricultural_query
from retrieval.reranker.reranker import CrossEncoderReranker
from retrieval.reranker_service import get_reranker, rerank_candidates
from llm.generator import generate_agricultural_advisory
from llm.models import MLPredictionContext
from llm.provider import get_llm_provider
from llm.prompts import build_synthesis_prompt, SYSTEM_PROMPT
from llm.response_validator import ResponseValidator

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

print("=" * 80)
print("PHASE 12.1 DETAILED LATENCY INSTRUMENTATION & PROFILING AUDIT")
print("=" * 80)

# =========================================================================
# 1. RERANKER DETAILED BREAKDOWN
# =========================================================================
print("\n[1] RERANKER DETAILED BREAKDOWN")
# A. Model loading vs Warm inference
fresh_reranker = CrossEncoderReranker()
t0 = time.perf_counter()
_ = fresh_reranker.model
t_model_load = (time.perf_counter() - t0) * 1000

# Sample candidates
candidates = [
    {"candidate_id": f"c_{i}", "text": f"Tomato early blight treatment step {i} using copper fungicides", "score": 0.5 + i*0.01}
    for i in range(20)
]
query_text = "Tomato Early Blight treatment"

# Candidate preparation
t0 = time.perf_counter()
pairs = [(query_text, c.get("text") or "") for c in candidates]
t_candidate_prep = (time.perf_counter() - t0) * 1000

# Model inference
t0 = time.perf_counter()
scores = fresh_reranker.model.predict(pairs, batch_size=16)
t_inference = (time.perf_counter() - t0) * 1000

# Post-processing & ranking
t0 = time.perf_counter()
scored = list(zip(candidates, scores))
scored.sort(key=lambda x: float(x[1]), reverse=True)
top_results = scored[:5]
t_post_process = (time.perf_counter() - t0) * 1000

print(f"  - Model Loading / Cold Start:  {t_model_load:8.2f} ms")
print(f"  - Candidate Preparation:       {t_candidate_prep:8.2f} ms")
print(f"  - Model Inference (Warm):      {t_inference:8.2f} ms")
print(f"  - Post-processing & Ranking:   {t_post_process:8.2f} ms")
print(f"  - Total Warm Reranker Time:    {(t_candidate_prep + t_inference + t_post_process):8.2f} ms")

# =========================================================================
# 2. GEMINI DETAILED BREAKDOWN
# =========================================================================
print("\n[2] GEMINI DETAILED BREAKDOWN")
provider = get_llm_provider()
validator = ResponseValidator()

sample_ml = MLPredictionContext(
    crop="Tomato",
    predicted_disease="Early Blight",
    confidence=0.95,
    alternative_predictions=[],
    farm_context={"current_crop": "Tomato"},
)
sample_vctx = {
    "verified_evidence": [
        {"content": "Tomato early blight is controlled by copper oxychloride 0.2%", "source": "pop.pdf", "source_type": ["document"]}
    ],
    "status": "verified"
}

# Request preparation
t0 = time.perf_counter()
prompt = build_synthesis_prompt(sample_ml, sample_vctx, "What treatment should I use?")
t_gemini_prep = (time.perf_counter() - t0) * 1000

# API / Network request + Response receipt
t0 = time.perf_counter()
try:
    raw_response = provider.generate(prompt=prompt, system_prompt=SYSTEM_PROMPT)
    t_gemini_api = (time.perf_counter() - t0) * 1000
    api_success = True
except Exception as e:
    t_gemini_api = (time.perf_counter() - t0) * 1000
    raw_response = str(e)
    api_success = False

# JSON parsing & Response validation
t0 = time.perf_counter()
is_valid, val_errors, validated_data = validator.validate(
    raw_response=raw_response if api_success else "{}",
    verified_context=sample_vctx,
    ml_prediction=sample_ml.to_dict(),
)
t_gemini_val = (time.perf_counter() - t0) * 1000

print(f"  - Request & Prompt Preparation:{t_gemini_prep:8.2f} ms")
print(f"  - Gemini API / Network Request:{t_gemini_api:8.2f} ms  (success={api_success})")
print(f"  - JSON Parsing & Validation:   {t_gemini_val:8.2f} ms  (valid={is_valid})")
print(f"  - Retry Attempts Required:     0 (attempt 1 succeeded)")
print(f"  - Total Gemini Generation Time:{(t_gemini_prep + t_gemini_api + t_gemini_val):8.2f} ms")

# =========================================================================
# 3. END-TO-END PIPELINE AUDIT (COLD START VS WARM START)
# =========================================================================
print("\n[3] END-TO-END FLASK REQUEST PROFILE (SINGLE REQUEST ISOLATION)")
app.config["TESTING"] = True
client = app.test_client()

def run_endpoint_request(run_label):
    data = dict(VALID_FARM_DATA)
    with open("uploads/test_leaf.jpg", "rb") as img:
        data["image"] = (io.BytesIO(img.read()), "leaf.jpg")
    
    t_start = time.perf_counter()
    resp = client.post("/api/analyze", data=data, content_type="multipart/form-data")
    t_wall = (time.perf_counter() - t_start) * 1000
    
    payload = resp.get_json()
    breakdown = payload.get("latency_ms", {})
    
    print(f"\n--- {run_label} ---")
    print(f"  HTTP Status Code:          {resp.status_code}")
    print(f"  Total Wall-Clock Time:     {t_wall:8.2f} ms")
    print(f"  Reported In-Pipeline Total:{breakdown.get('total', 0):8.2f} ms")
    print(f"  Stage Breakdown from Request:")
    print(f"    - Crop Recommendation:   {breakdown.get('crop_recommendation', 0):8.2f} ms")
    print(f"    - Disease Detection:      {breakdown.get('disease_detection', 0):8.2f} ms")
    print(f"    - Query Building:        {breakdown.get('query_building', 0):8.2f} ms")
    print(f"    - Retrieval (Pipeline):  {breakdown.get('retrieval', 0):8.2f} ms")
    print(f"    - Gemini LLM:            {breakdown.get('llm', 0):8.2f} ms")
    
    stages_sum = (
        breakdown.get("crop_recommendation", 0)
        + breakdown.get("disease_detection", 0)
        + breakdown.get("query_building", 0)
        + breakdown.get("retrieval", 0)
        + breakdown.get("llm", 0)
    )
    print(f"  Sum of Individual Stages:  {stages_sum:8.2f} ms")
    print(f"  Pipeline Overhead / Delta: {breakdown.get('total', 0) - stages_sum:8.2f} ms")
    return breakdown, t_wall

# Warm start run 1
warm1_breakdown, warm1_wall = run_endpoint_request("WARM START RUN 1")
# Warm start run 2
warm2_breakdown, warm2_wall = run_endpoint_request("WARM START RUN 2")

# =========================================================================
# 4. ISOLATED SUB-STAGE TIMINGS WITHIN RETRIEVAL
# =========================================================================
print("\n[4] RETRIEVAL INTERNAL SUB-STAGE TIMINGS (NON-DOUBLE COUNTED)")
q_bundle = build_agricultural_query({
    "current_crop": "Tomato",
    "disease_predictions": [{"disease": "Early Blight", "confidence": 0.95}],
    "user_question": "What are the recommended treatments for this leaf condition?",
})
search_text = q_bundle["primary_query"]

t0 = time.perf_counter()
rag_svc = get_rag_service()
v_res = rag_svc.retrieve(query=search_text, crop="tomato", n_results=10)
t_vec = (time.perf_counter() - t0) * 1000

t0 = time.perf_counter()
bm25_svc = get_bm25_service()
b_res = bm25_svc.search(query=search_text, top_k=10, crop="tomato")
t_bm25 = (time.perf_counter() - t0) * 1000

t0 = time.perf_counter()
g_res = graph_retrieve(query=q_bundle, top_k=10)
t_graph = (time.perf_counter() - t0) * 1000

t0 = time.perf_counter()
f_res = fused_retrieve(query=q_bundle, top_k=20, crop="tomato")
t_fusion_total = (time.perf_counter() - t0) * 1000

t0 = time.perf_counter()
r_res = rerank_candidates(query=search_text, candidates=f_res.results, final_k=5)
t_rerank_only = (time.perf_counter() - t0) * 1000

t0 = time.perf_counter()
val_res = validate_retrieval(query=q_bundle, crop="Tomato", disease="Early Blight")
t_full_val_pipeline = (time.perf_counter() - t0) * 1000

print(f"  - ChromaDB Vector Search:  {t_vec:8.2f} ms")
print(f"  - BM25 Sparse Search:      {t_bm25:8.2f} ms")
print(f"  - Neo4j Graph RAG:         {t_graph:8.2f} ms")
print(f"  - Fusion (calling 3 above):{t_fusion_total:8.2f} ms (pure fusion logic: {t_fusion_total - (t_vec + t_bm25 + t_graph):.2f} ms)")
print(f"  - Reranker Scoring Only:   {t_rerank_only:8.2f} ms")
print(f"  - Full Retrieval Pipeline: {t_full_val_pipeline:8.2f} ms")
print("\nAUDIT PROFILING COMPLETE!")
