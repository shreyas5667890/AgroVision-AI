import sys
from pathlib import Path

root = Path(__file__).resolve().parent.parent
if str(root) not in sys.path:
    sys.path.insert(0, str(root))

import json
from unittest.mock import MagicMock, patch
from neo4j.exceptions import ServiceUnavailable, SessionExpired

from retrieval.graph.connection import Neo4jConnection
from retrieval.graph.rag_retriever import GraphRAGRetriever
from retrieval.graph_service import get_graph_importer
from retrieval.graph_rag_service import get_graph_rag_service, graph_retrieve
from retrieval.fusion_service import fused_retrieve
from retrieval.crag_service import execute_crag
from retrieval.evidence_service import validate_retrieval
from app import app
import io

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

print("=" * 70)
print("TESTING NEO4J SCENARIOS A - E IN END-TO-END PIPELINE")
print("=" * 70)

# SCENARIO A: Neo4j Running Normally
print("\n--- SCENARIO A: Neo4j Running Normally ---")
rag_resp_a = graph_retrieve({"current_crop": "tomato", "disease_predictions": [{"disease": "Early Blight"}]}, top_k=5)
print("Graph available:", rag_resp_a.get("available"))
print("Graph fact count:", len(rag_resp_a.get("results", [])))
print("Graph error:", rag_resp_a.get("error"))

# SCENARIO B: Neo4j Unavailable (Connection refused / Offline)
print("\n--- SCENARIO B: Neo4j Offline / Unavailable ---")
bad_conn = Neo4jConnection(uri="bolt://127.0.0.1:59999")
offline_retriever = GraphRAGRetriever(connection=bad_conn, in_memory_store=None)
rag_resp_b = offline_retriever.retrieve({"current_crop": "tomato", "disease_predictions": [{"disease": "Early Blight"}]}, top_k=5)
print("Graph available:", rag_resp_b.available)
print("Graph fact count:", len(rag_resp_b.results))
print("Graph error:", rag_resp_b.get("error"))

# Test how fusion_service behaves when graph_retrieve returns unavailable
with patch("retrieval.fusion_service.graph_retrieve", return_value=rag_resp_b):
    fused_b = fused_retrieve({"user_question": "Tomato Early Blight", "current_crop": "tomato", "disease": "Early Blight"}, top_k=5)
    print("Fusion available:", fused_b.available)
    print("Fusion returned count:", len(fused_b.results))
    print("Fusion errors:", fused_b.errors)
    print("Fusion metrics:", fused_b.metrics)

# SCENARIO C: Neo4j Connection Failure During Request (e.g. SessionExpired / ServiceUnavailable)
print("\n--- SCENARIO C: Neo4j Failure During Request ---")
with patch.object(Neo4jConnection, "execute_query", side_effect=ServiceUnavailable("Database cluster failover in progress")):
    fused_c = fused_retrieve({"user_question": "Tomato Early Blight", "current_crop": "tomato", "disease": "Early Blight"}, top_k=5)
    print("Fusion available:", fused_c.available)
    print("Fusion candidates returned:", len(fused_c.results))
    print("Fusion errors:", fused_c.errors)

# SCENARIO D: Neo4j Returns Empty Result (Query entity not found in graph)
print("\n--- SCENARIO D: Neo4j Returns Empty Result ---")
rag_resp_d = graph_retrieve({"current_crop": "dragonfruit", "disease_predictions": [{"disease": "Nonexistent Blight"}]}, top_k=5)
print("Graph available:", rag_resp_d.get("available"))
print("Graph fact count:", len(rag_resp_d.get("results", [])))
print("Graph error:", rag_resp_d.get("error"))
fused_d = fused_retrieve({"user_question": "Dragonfruit non-existent", "current_crop": "dragonfruit", "disease": "Nonexistent Blight"}, top_k=5)
print("Fusion available with empty graph:", fused_d.available)
print("Fusion candidates returned:", len(fused_d.results))
print("Fusion errors:", fused_d.errors)

# SCENARIO E: Neo4j Timeout / Error
print("\n--- SCENARIO E: Neo4j Timeout / Error ---")
with patch("retrieval.fusion_service.graph_retrieve", side_effect=TimeoutError("Neo4j socket read timed out after 5.0s")):
    fused_e = fused_retrieve({"user_question": "Tomato Early Blight", "current_crop": "tomato", "disease": "Early Blight"}, top_k=5)
    print("Fusion available after timeout:", fused_e.available)
    print("Fusion candidates returned:", len(fused_e.results))
    print("Fusion errors:", fused_e.errors)

# Check End-to-End Flask Endpoint under Scenario B (Neo4j Offline)
print("\n--- Flask /api/analyze End-to-End under Scenario B ---")
client = app.test_client()
data = dict(VALID_FARM_DATA)
img_bytes = open("uploads/test_leaf.jpg", "rb").read()
data["image"] = (io.BytesIO(img_bytes), "leaf.jpg")

with patch("retrieval.fusion_service.graph_retrieve", return_value={"available": False, "results": [], "error": "Neo4j connection refused: bolt://localhost:7687"}):
    resp = client.post("/api/analyze", data=data, content_type="multipart/form-data")
    print("HTTP Status Code:", resp.status_code)
    payload = resp.get_json()
    print("success:", payload.get("success"))
    print("degraded:", payload.get("degraded"))
    print("degraded_components:", payload.get("degraded_components"))
    print("retrieval degraded flag:", payload.get("retrieval", {}).get("degraded"))
    print("retrieval errors:", payload.get("retrieval", {}).get("errors"))
    print("verified evidence count:", len(payload.get("verified_evidence", [])))
    print("advisory crop:", payload.get("advisory", {}).get("crop") if payload.get("advisory") else None)
