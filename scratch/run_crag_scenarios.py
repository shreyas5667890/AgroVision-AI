"""
Script to execute the 5 required agricultural queries through the CRAG pipeline.
Saves structured JSON and prints human-readable verification outputs.
"""

from __future__ import annotations

import io
import json
import os
import sys
import time

# Ensure UTF-8 output on Windows
sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding="utf-8", errors="replace")

# Add project root to sys.path
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from retrieval.crag_service import execute_crag


SCENARIOS = [
    {
        "name": "Scenario 1: Tomato Early Blight treatment",
        "query": "What are the chemical and organic treatments for Tomato Early Blight?",
        "crop": "Tomato",
        "disease": "Early Blight",
        "expected_intent": "disease_treatment",
    },
    {
        "name": "Scenario 2: Tomato Early Blight symptoms",
        "query": "What are the visual leaf symptoms of Tomato Early Blight?",
        "crop": "Tomato",
        "disease": "Early Blight",
        "expected_intent": "disease_symptoms",
    },
    {
        "name": "Scenario 3: Corn Turcicum Leaf Blight pathogen",
        "query": "What causal organism or pathogen causes Turcicum Leaf Blight in Corn?",
        "crop": "Corn",
        "disease": "Turcicum Leaf Blight",
        "expected_intent": "disease_symptoms",
    },
    {
        "name": "Scenario 4: Tomato soil suitability",
        "query": "What soil conditions, pH range, and drainage are suitable for Tomato cultivation?",
        "crop": "Tomato",
        "disease": None,
        "expected_intent": "crop_cultivation",
    },
    {
        "name": "Scenario 5: Rice Brown Spot symptoms (Negative / Edge case)",
        "query": "What are the symptoms and pathogen for Rice Brown Spot disease?",
        "crop": "Rice",
        "disease": "Brown Spot",
        "expected_intent": "disease_symptoms",
    },
]

def run_scenarios():
    print("=" * 80)
    print("PHASE 8: CORRECTIVE RAG (CRAG) INTEGRATION SCENARIOS")
    print("=" * 80)

    summary_results = []

    for i, s in enumerate(SCENARIOS, 1):
        print(f"\n[{i}/5] Running {s['name']}...")
        print(f"  Input Query: {s['query']}")
        print(f"  Crop: {s['crop']} | Disease: {s['disease']}")

        t0 = time.time()
        res = execute_crag(
            query=s["query"],
            crop=s["crop"],
            disease=s["disease"],
            candidate_k=20,
            final_k=5,
        )
        elapsed = (time.time() - t0) * 1000

        print(f"  Status: {res.status}")
        print(f"  Attempts: {res.attempts}")
        print(f"  Confidence Score: {res.confidence_score:.4f} (Threshold: {res.relevance.get('threshold', 0.60)})")
        print(f"  Was Corrected: {res.was_corrected}")
        if res.was_corrected:
            print(f"  Rewritten Query: {res.rewritten_query}")
            print(f"  Correction Reason: {res.correction.get('reason')}")
        print(f"  Final Evidence Count: {len(res.final_evidence)}")
        print(f"  Latency: {elapsed:.2f} ms")

        # Top evidence preview
        if res.final_evidence:
            top_ev = res.final_evidence[0]
            cand_id = top_ev.get("candidate_id")
            src_type = top_ev.get("source_type") or top_ev.get("provenance", {}).get("source_type")
            rel_score = top_ev.get("relevance_score", 0.0)
            rerank_score = top_ev.get("reranker_score", 0.0)
            text_preview = (top_ev.get("text") or top_ev.get("fact") or "")[:120].replace("\n", " ")
            print(f"  Top Evidence [{cand_id} | {src_type} | RelScore={rel_score:.3f} | Rerank={rerank_score:.3f}]:")
            print(f"    \"{text_preview}...\"")

        print("  Trace Summary:")
        for t in res.trace:
            print(f"    Attempt {t.get('attempt')}: score={t.get('relevance_score'):.3f}, action={t.get('action')}, query=\"{t.get('query')[:50]}...\"")

        summary_results.append({
            "scenario": s["name"],
            "input_query": s["query"],
            "crop": s["crop"],
            "disease": s["disease"],
            "status": res.status,
            "attempts": res.attempts,
            "confidence_score": res.confidence_score,
            "was_corrected": res.was_corrected,
            "rewritten_query": res.rewritten_query,
            "correction_reason": res.correction.get("reason"),
            "evidence_count": len(res.final_evidence),
            "latency_ms": elapsed,
            "trace": res.trace,
        })

    # Save to scratch json
    out_file = os.path.join(os.path.dirname(__file__), "crag_scenarios_results.json")
    with open(out_file, "w", encoding="utf-8") as f:
        json.dump(summary_results, f, indent=2)
    print(f"\n[OK] Scenario execution complete. Results saved to {out_file}")

if __name__ == "__main__":
    run_scenarios()
