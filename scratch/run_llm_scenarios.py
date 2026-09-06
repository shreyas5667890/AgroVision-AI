"""
Scenario Execution Script for Phase 10: LLM Evidence Synthesis.

Runs the 5 required agricultural test cases through the complete end-to-end pipeline:
Context -> Hybrid Retrieval -> Fusion -> Reranker -> CRAG -> Evidence Validation -> LLM Synthesis.
"""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path
from typing import Any

# Ensure project root is on sys.path
PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from llm.advisory_service import get_advisory_service

SCENARIOS = [
    {
        "id": "scenario_1",
        "name": "Scenario 1: Tomato Early Blight (High Confidence ML Prediction 0.92)",
        "query": "treatment for early blight on tomato",
        "ml_predictions": {
            "crop": "Tomato",
            "predicted_disease": "Tomato Early Blight",
            "confidence": 0.92,
            "alternative_predictions": [
                {"disease": "Tomato Late Blight", "confidence": 0.05},
                {"disease": "Tomato Healthy", "confidence": 0.02},
            ],
            "farm_context": {
                "soil": "Clay Loam",
                "weather": "Humid and Warm",
                "location": "Karnataka, India",
                "growth_stage": "Vegetative to Flowering",
            },
        },
        "crop": "Tomato",
        "disease": "Early Blight",
    },
    {
        "id": "scenario_2",
        "name": "Scenario 2: Tomato Early Blight (Symptoms and Management)",
        "query": "symptoms and management of tomato early blight",
        "ml_predictions": {
            "crop": "Tomato",
            "predicted_disease": "Early Blight",
            "confidence": 0.85,
            "farm_context": {
                "soil": "Sandy Loam",
                "weather": "Frequent rain, 26C",
                "growth_stage": "Fruiting",
            },
        },
        "crop": "Tomato",
        "disease": "Early Blight",
    },
    {
        "id": "scenario_3",
        "name": "Scenario 3: Corn Turcicum Leaf Blight",
        "query": "control measures for corn turcicum leaf blight",
        "ml_predictions": {
            "crop": "Maize",
            "predicted_disease": "Turcicum Leaf Blight",
            "confidence": 0.78,
            "farm_context": {
                "weather": "Moderate temperature, high humidity",
            },
        },
        "crop": "Maize",
        "disease": "Turcicum Leaf Blight",
    },
    {
        "id": "scenario_4",
        "name": "Scenario 4: Soil Suitability & Management for Tomato",
        "query": "soil suitability and nutrient management for tomato cultivation",
        "ml_predictions": {
            "crop": "Tomato",
            "predicted_disease": None,
            "confidence": None,
            "farm_context": {
                "soil": "Loamy soil, pH 6.5",
                "weather": "Warm season",
            },
        },
        "crop": "Tomato",
        "disease": None,
    },
    {
        "id": "scenario_5",
        "name": "Scenario 5: Negative / Unsupported Case: Rice Brown Spot",
        "query": "treatment for brown spot on rice",
        "ml_predictions": {
            "crop": "Rice",
            "predicted_disease": "Brown Spot",
            "confidence": 0.65,
            "farm_context": {
                "weather": "Monsoon season",
            },
        },
        "crop": "Rice",
        "disease": "Brown Spot",
    },
]


def run_scenarios() -> None:
    service = get_advisory_service()
    print("=" * 80)
    print("PHASE 10: END-TO-END LLM SYNTHESIS SCENARIO EXECUTION")
    print("=" * 80)

    results: list[dict[str, Any]] = []

    for sc in SCENARIOS:
        print(f"\n>>> Running {sc['name']}...")
        start = time.perf_counter()
        adv = service.generate_advisory(
            query=sc["query"],
            ml_predictions=sc["ml_predictions"],
            farm_context=sc["ml_predictions"].get("farm_context"),
            crop=sc["crop"],
            disease=sc["disease"],
        )
        elapsed = (time.perf_counter() - start) * 1000.0

        meta = adv.get("metadata", {})
        print(f"  Target Crop: {adv.get('crop')}")
        print(f"  Predicted Disease: {adv.get('predicted_disease')} (Confidence: {adv.get('confidence')})")
        print(f"  Evidence Status: {meta.get('evidence_status')} (Verified: {meta.get('verified_evidence_count')}, Conflicts: {meta.get('conflicts_count')})")
        print(f"  Validation Status: {adv.get('validation_status')}")
        print(f"  Cause: {adv.get('cause')}")
        print(f"  Symptoms ({len(adv.get('symptoms', []))}): {adv.get('symptoms')[:2]}")
        print(f"  Treatments ({len(adv.get('treatment', []))}):")
        for t in adv.get("treatment", []):
            print(f"    - [{t.get('chemical') or 'No chemical'}] {t.get('treatment')} (Dose: {t.get('dosage')}, Src: {t.get('source')})")
        print(f"  Uncertainty: {adv.get('uncertainty')}")
        print(f"  Citations Count: {len(adv.get('evidence', []))}")
        print(f"  Latency: Total {meta.get('total_latency_ms', 0):.2f} ms | LLM {meta.get('generation_latency_ms', 0):.2f} ms")

        results.append({
            "scenario": sc["name"],
            "response": adv,
        })

    # Save results to scratch/llm_scenario_results.json
    out_path = "scratch/llm_scenario_results.json"
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2)
    print(f"\n[OK] All 5 scenarios executed and saved to {out_path}.")


if __name__ == "__main__":
    run_scenarios()
