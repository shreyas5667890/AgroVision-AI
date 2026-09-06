"""
Script to execute the 5 required agricultural queries through the complete Evidence Validation pipeline.
Saves structured JSON and outputs verification details.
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

from retrieval.evidence_service import validate_retrieval

SCENARIOS = [
    {
        "name": "Scenario 1: Tomato Early Blight treatment",
        "query": "What are the chemical and organic treatments for Tomato Early Blight?",
        "crop": "Tomato",
        "disease": "Early Blight",
    },
    {
        "name": "Scenario 2: Tomato Early Blight symptoms",
        "query": "What are the visual leaf symptoms of Tomato Early Blight?",
        "crop": "Tomato",
        "disease": "Early Blight",
    },
    {
        "name": "Scenario 3: Corn Turcicum Leaf Blight pathogen",
        "query": "What causal organism or pathogen causes Turcicum Leaf Blight in Corn?",
        "crop": "Corn",
        "disease": "Turcicum Leaf Blight",
    },
    {
        "name": "Scenario 4: Tomato soil suitability",
        "query": "What soil conditions, pH range, and drainage are suitable for Tomato cultivation?",
        "crop": "Tomato",
        "disease": None,
    },
    {
        "name": "Scenario 5: Rice Brown Spot symptoms (Negative / Edge case)",
        "query": "What are the symptoms and pathogen for Rice Brown Spot disease?",
        "crop": "Rice",
        "disease": "Brown Spot",
    },
]

def run_scenarios():
    print("=" * 80)
    print("PHASE 9: EVIDENCE VALIDATION INTEGRATION SCENARIOS")
    print("=" * 80)

    summary_results = []

    for i, s in enumerate(SCENARIOS, 1):
        print(f"\n[{i}/5] Running {s['name']}...")
        print(f"  Input Query: {s['query']}")
        print(f"  Crop: {s['crop']} | Disease: {s['disease']}")

        t0 = time.time()
        vctx = validate_retrieval(
            query=s["query"],
            crop=s["crop"],
            disease=s["disease"],
            candidate_k=20,
            final_k=5,
        )
        elapsed = (time.time() - t0) * 1000

        summary = vctx.validation_summary
        print(f"  Validation Status: {vctx.status}")
        print(f"  CRAG Status: {vctx.crag_status} (Confidence: {vctx.crag_confidence:.4f})")
        print(f"  Candidates Total: {summary.get('total')}")
        print(f"  Verified Count: {summary.get('verified')}")
        print(f"  Rejected Count: {summary.get('rejected')}")
        print(f"  Duplicate Count: {summary.get('duplicates')}")
        print(f"  Conflict Count: {summary.get('conflicted')}")
        print(f"  Latency: {elapsed:.2f} ms")

        # Top verified evidence
        if vctx.verified_evidence:
            top_ev = vctx.verified_evidence[0]
            cand_id = top_ev.get("candidate_id")
            src_type = top_ev.get("source_type")
            rel_score = top_ev.get("relevance_score", 0.0)
            doc_id = top_ev.get("document_id")
            page = top_ev.get("page")
            content_preview = top_ev.get("content", "")[:120].replace("\n", " ")
            print(f"  Top Verified Evidence [{cand_id} | {src_type} | RelScore={rel_score:.3f} | Doc={doc_id} | Page={page}]:")
            print(f"    \"{content_preview}...\"")
        else:
            print("  Top Verified Evidence: None (No evidence met verification criteria)")

        # Rejection reasons if any
        if vctx.rejected_evidence:
            reasons = set()
            for r in vctx.rejected_evidence:
                for reason in r.get("validation_reasons", []):
                    reasons.add(reason)
            print(f"  Rejection Reasons: {sorted(list(reasons))}")

        # Provenance summary
        prov = vctx.get("provenance", {})
        print(f"  Verified Sources: {prov.get('sources')}")

        summary_results.append({
            "scenario": s["name"],
            "query": s["query"],
            "crop": s["crop"],
            "disease": s["disease"],
            "status": vctx.status,
            "crag_status": vctx.crag_status,
            "crag_confidence": vctx.crag_confidence,
            "total_candidates": summary.get("total"),
            "verified_count": summary.get("verified"),
            "rejected_count": summary.get("rejected"),
            "duplicate_count": summary.get("duplicates"),
            "conflict_count": summary.get("conflicted"),
            "top_verified": vctx.verified_evidence[0] if vctx.verified_evidence else None,
            "rejected_reasons": sorted(list({r for item in vctx.rejected_evidence for r in item.get("validation_reasons", [])})),
            "provenance": prov,
            "latency_ms": elapsed,
        })

    out_file = os.path.join(os.path.dirname(__file__), "evidence_scenarios_results.json")
    with open(out_file, "w", encoding="utf-8") as f:
        json.dump(summary_results, f, indent=2)
    print(f"\n[OK] Scenario execution complete. Results saved to {out_file}")

if __name__ == "__main__":
    run_scenarios()
