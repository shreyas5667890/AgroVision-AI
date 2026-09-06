"""
Unit and integration test suite for the Context-Aware Query Builder.

Tests:
1. Complete context (current_crop, disease, soil, weather, location, season, growth_stage, question)
2. Missing weather
3. Missing soil
4. Missing location
5. Disease-only query
6. Crop-only query
7. Critical distinction: current_crop != recommended_crop (current_crop=tomato, recommended_crop=onion)
8. Multiple disease predictions
9. Disease label normalization (parse_disease_label)
10. Empty optional fields (no fabricated values)
11. Dual retrieval execution against ChromaDB and BM25 (Step 14 & 15)
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

# Add project root to sys.path
PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from llm.rag_service import get_rag_service
from retrieval.bm25_service import bm25_search
from retrieval.query_builder import (
    build_agricultural_query,
    build_context_aware_query,
    parse_disease_label,
)


def test_1_complete_context():
    payload = {
        "current_crop": "tomato",
        "recommended_crop": "maize",
        "disease_predictions": [
            {"disease": "Tomato___Early_blight", "confidence": 0.89}
        ],
        "soil": {"nitrogen": 90, "phosphorus": 42, "ph": 6.5},
        "weather": {"temperature": 28.0, "humidity": 85.0, "rainfall": 210.0},
        "location": "Varanasi, UP",
        "season": "Kharif",
        "growth_stage": "Fruiting",
        "user_question": "What fungicide should I apply?",
    }
    bundle = build_context_aware_query(payload)
    q = bundle["primary_query"]
    ctx = bundle["structured_context"]

    assert "Tomato" in q
    assert "Early blight" in q
    assert "high humidity" in q or "rainfall" in q
    assert "fungicide" in q.lower()
    assert ctx["location"] == "Varanasi, UP"
    assert ctx["season"] == "Kharif"
    assert ctx["growth_stage"] == "Fruiting"
    assert bundle["retrieval_filters"]["crop"] == "tomato"
    print("PASS: Test 1 - Complete Context")


def test_2_missing_weather():
    payload = {
        "current_crop": "rice",
        "disease_predictions": [
            {"disease": "Brown Spot", "confidence": 0.92}
        ],
        "soil": {"nitrogen": 80, "ph": 6.0},
        "weather": None,
        "user_question": "What are the symptoms and treatment?",
    }
    bundle = build_context_aware_query(payload)
    q = bundle["primary_query"]
    ctx = bundle["structured_context"]

    assert "Rice" in q
    assert "Brown spot" in q
    assert ctx["weather"] is None
    assert bundle["retrieval_filters"]["crop"] == "rice"
    print("PASS: Test 2 - Missing Weather")


def test_3_missing_soil():
    payload = {
        "current_crop": "coffee",
        "disease_predictions": [
            {"disease": "Coffee___Rust", "confidence": 0.88}
        ],
        "soil": None,
        "weather": {"humidity": 80},
        "user_question": "How to treat rust?",
    }
    bundle = build_context_aware_query(payload)
    q = bundle["primary_query"]
    ctx = bundle["structured_context"]

    assert "Coffee" in q
    assert "Rust" in q
    assert ctx["soil"] is None
    print("PASS: Test 3 - Missing Soil")


def test_4_missing_location():
    payload = {
        "current_crop": "apple",
        "disease_predictions": [
            {"disease": "Apple___Apple_scab", "confidence": 0.95}
        ],
        "soil": {"ph": 6.8},
        "weather": {"humidity": 75},
        "location": None,
        "user_question": "Can I spray mancozeb?",
    }
    bundle = build_context_aware_query(payload)
    ctx = bundle["structured_context"]

    assert ctx["location"] is None
    # Ensure no fabricated state or city appears
    assert "maharashtra" not in bundle["primary_query"].lower()
    assert "delhi" not in bundle["primary_query"].lower()
    print("PASS: Test 4 - Missing Location (No Fabrication)")


def test_5_disease_only():
    payload = {
        "disease_predictions": [
            {"disease": "Apple___Apple_scab", "confidence": 0.91}
        ]
    }
    bundle = build_context_aware_query(payload)
    q = bundle["primary_query"]

    assert "Apple" in q
    assert "Apple scab" in q
    assert bundle["retrieval_filters"]["crop"] == "apple"
    assert bundle["intent"] == "disease_treatment_and_management"
    print("PASS: Test 5 - Disease Only Context")


def test_6_crop_only():
    payload = {
        "crop": "corn",
        "confidence": 0.88,
        "top_alternatives": ["sorghum", "soybean"],
        "soil": {"nitrogen": 110, "ph": 6.5},
        "weather": {"temperature": 30, "rainfall": 150},
    }
    bundle = build_context_aware_query(payload)
    q = bundle["primary_query"]

    assert "Corn" in q
    assert bundle["retrieval_filters"]["crop"] == "corn"
    assert bundle["intent"] == "crop_cultivation"
    print("PASS: Test 6 - Crop Only Context (Backward Compatible)")


def test_7_critical_distinction_current_vs_recommended():
    """
    CRITICAL REQUIREMENT:
    current_crop = 'tomato'
    recommended_crop = 'onion'
    disease = 'Early Blight'

    The query must focus on 'Tomato Early Blight' and NEVER substitute 'Onion'.
    """
    payload = {
        "current_crop": "tomato",
        "recommended_crop": "onion",
        "detected_disease": "Early Blight",
        "weather": {"humidity": 85},
        "user_question": "How should I treat this?",
    }
    bundle = build_context_aware_query(payload)
    q = bundle["primary_query"]
    ctx = bundle["structured_context"]

    # Must contain current_crop
    assert "Tomato" in q
    # Must contain disease
    assert "Early blight" in q
    # Must NOT substitute recommended_crop in the disease query subject
    assert not q.startswith("Onion")
    assert "Onion Early blight" not in q
    # Retrieval filter crop must be the current crop
    assert bundle["retrieval_filters"]["crop"] == "tomato"
    # recommended_crop is preserved in structured context
    assert ctx["recommended_crop"] == "onion"
    assert ctx["current_crop"] == "tomato"
    print("PASS: Test 7 - Critical Distinction (Current Crop != Recommended Crop)")


def test_8_multiple_disease_predictions():
    payload = {
        "current_crop": "tomato",
        "disease_predictions": [
            {"disease": "Tomato___Early_blight", "confidence": 0.72},
            {"disease": "Tomato___Late_blight", "confidence": 0.21},
            {"disease": "Tomato___Septoria_leaf_spot", "confidence": 0.05},
        ],
    }
    bundle = build_context_aware_query(payload)
    q = bundle["primary_query"]
    preds = bundle["structured_context"]["disease_predictions"]

    assert len(preds) == 3
    assert preds[0]["disease"] == "Early blight"
    assert preds[1]["disease"] == "Late blight"
    # Differential alternative mentioned due to confidence >= 0.15
    assert "Late blight" in q
    print("PASS: Test 8 - Multiple Disease Predictions Ranking")


def test_9_disease_label_normalization():
    cases = [
        ("Tomato___Early_blight", ("Tomato", "Early blight")),
        ("Corn_(maize)___Common_rust_", ("Corn", "Common rust")),
        ("Pepper__bell___Bacterial_spot", ("Pepper bell", "Bacterial spot")),
        ("Apple___Apple_scab", ("Apple", "Apple scab")),
        ("Tomato___healthy", ("Tomato", "Healthy")),
        ("Rice — Brown spot", ("Rice", "Brown spot")),
        ("Early blight", ("unknown", "Early blight")),
    ]
    for raw, expected in cases:
        parsed = parse_disease_label(raw)
        assert parsed == expected, f"Failed for {raw}: got {parsed}, expected {expected}"
    print("PASS: Test 9 - Disease Label Normalization")


def test_10_empty_optional_fields():
    payload = {
        "current_crop": "tomato",
        "detected_disease": "Leaf Mold",
    }
    bundle = build_context_aware_query(payload)
    ctx = bundle["structured_context"]

    assert ctx["soil"] is None
    assert ctx["weather"] is None
    assert ctx["location"] is None
    assert ctx["season"] is None
    assert ctx["growth_stage"] is None
    assert ctx["user_question"] is None
    assert ctx["recommended_crop"] is None
    print("PASS: Test 10 - Empty Optional Fields")


def test_11_chromadb_and_bm25_retrieval():
    """Verify that generated queries execute cleanly against both ChromaDB and BM25."""
    rag = get_rag_service()

    # Query 1: Tomato Early Blight under high humidity
    payload1 = {
        "current_crop": "tomato",
        "recommended_crop": "onion",
        "detected_disease": "Early Blight",
        "weather": {"humidity": 85},
        "user_question": "How should I treat this?",
    }
    bundle1 = build_context_aware_query(payload1)
    q1 = bundle1["primary_query"]
    filter_crop1 = bundle1["retrieval_filters"]["crop"]

    print(f"\n--- Testing Dual Retrieval on Generated Query 1 ---")
    print(f"Generated Query: '{q1}'")
    print(f"Filter Crop: '{filter_crop1}'")

    chroma_res1 = rag.retrieve(query=q1, crop=filter_crop1, n_results=2)
    bm25_res1 = bm25_search(query=q1, top_k=2, crop=filter_crop1)

    assert chroma_res1["success"] is True
    assert len(chroma_res1["chunks"]) > 0
    assert len(bm25_res1) > 0
    print(f"ChromaDB returned {len(chroma_res1['chunks'])} chunks | Top Chunk: {chroma_res1['chunks'][0]['chunk_id']}")
    print(f"BM25 returned {len(bm25_res1)} chunks | Top Chunk: {bm25_res1[0]['chunk_id']}")

    # Query 2: Apple Scab Disease Only
    payload2 = {
        "disease_predictions": [
            {"disease": "Apple___Apple_scab", "confidence": 0.94}
        ]
    }
    bundle2 = build_context_aware_query(payload2)
    q2 = bundle2["primary_query"]
    filter_crop2 = bundle2["retrieval_filters"]["crop"]

    print(f"\n--- Testing Dual Retrieval on Generated Query 2 ---")
    print(f"Generated Query: '{q2}'")
    print(f"Filter Crop: '{filter_crop2}'")

    chroma_res2 = rag.retrieve(query=q2, crop=filter_crop2, n_results=2)
    bm25_res2 = bm25_search(query=q2, top_k=2, crop=filter_crop2)

    assert chroma_res2["success"] is True
    assert len(chroma_res2["chunks"]) > 0
    assert len(bm25_res2) > 0
    print(f"ChromaDB returned {len(chroma_res2['chunks'])} chunks | Top Chunk: {chroma_res2['chunks'][0]['chunk_id']}")
    print(f"BM25 returned {len(bm25_res2)} chunks | Top Chunk: {bm25_res2[0]['chunk_id']}")

    print("\nPASS: Test 11 - Dual ChromaDB and BM25 Compatibility Verified")


if __name__ == "__main__":
    test_1_complete_context()
    test_2_missing_weather()
    test_3_missing_soil()
    test_4_missing_location()
    test_5_disease_only()
    test_6_crop_only()
    test_7_critical_distinction_current_vs_recommended()
    test_8_multiple_disease_predictions()
    test_9_disease_label_normalization()
    test_10_empty_optional_fields()
    test_11_chromadb_and_bm25_retrieval()
    print("\nALL 11 UNIT AND INTEGRATION TESTS PASSED SUCCESSFULLY!")
