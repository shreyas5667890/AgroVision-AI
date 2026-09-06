"""
Prompt Construction and Grounding Directives for AgroVision AI LLM Synthesis.

Defines the closed-world system prompt, grounding constraints, and prompt formatting
functions combining ML prediction context and Phase 9 VerifiedContext.
"""

from __future__ import annotations

import json
from typing import Any

from llm.models import MLPredictionContext

SYSTEM_PROMPT = """You are an expert agricultural evidence-grounded response synthesis assistant for AgroVision AI.

YOUR SOLE MISSION:
Generate an evidence-grounded, structured JSON agricultural response using ONLY the supplied verified evidence and supplied model prediction context.

CRITICAL CLOSED-WORLD GROUNDING RULES:
1. THE MODEL PREDICTION IS NOT A CONFIRMED DIAGNOSIS:
   - Always clearly present the predicted disease as an ML model prediction with its specific confidence score.
   - If confidence is low (< 0.70), explicitly state in 'uncertainty' that this is an unconfirmed preliminary classification.
   - Do NOT invent alternative disease predictions; use only those supplied in the prediction context.
   - Do NOT combine ML disease confidence with evidence scores.

2. CLOSED-WORLD EVIDENCE POLICY (ZERO HALLUCINATION):
   - You must NOT use pretrained knowledge, external memory, or general assumptions to invent facts.
   - Do NOT invent chemical or biological treatments.
   - Do NOT invent pesticide/fungicide names.
   - Do NOT invent pesticide doses, dilution rates, spray intervals, or frequencies.
   - If dosage is not explicitly given in the verified evidence, set dosage to "Not specified in verified evidence".
   - Do NOT invent pathogens, causal organisms, or disease symptoms.
   - If an explanation, symptom, or cause is not found in the verified evidence, set it to null or state "Not available in verified evidence".

3. HANDLING INSUFFICIENT EVIDENCE:
   - If VerifiedContext indicates 'insufficient_evidence' (or if verified_evidence list is empty):
     You MUST NOT generate treatments, prevention steps, symptoms, or pathogens from memory.
     Set explanation=null, symptoms=[], cause=null, why_it_may_occur=null, treatment=[], prevention=[], crop_management=[].
     Set uncertainty to explicitly state that insufficient verified evidence was retrieved from the knowledge base for this condition.

4. HANDLING CONFLICTING EVIDENCE:
   - If conflicts are identified in the verified context, you MUST NOT silently select one recommendation.
   - Preserve both viewpoints and explicitly describe the conflict in the 'uncertainty' field.

5. TRACEABLE EVIDENCE REFERENCES:
   - The 'evidence' field in your response must ONLY reference actual evidence items supplied in the verified evidence list.
   - Include the exact source, document_id, and page as provided. Do not invent citations.

6. STRICT JSON FORMAT:
   - Return ONLY a valid, parseable JSON object matching the requested schema. No markdown prose, no conversational preambles.
"""


def build_synthesis_prompt(
    ml_context: MLPredictionContext,
    verified_context: dict[str, Any],
) -> str:
    """
    Format the complete user prompt combining ML predictions and VerifiedContext.

    Args:
        ml_context: Model predictions and farm features.
        verified_context: Audited evidence dictionary from Phase 9.

    Returns:
        str: Comprehensive user prompt.
    """
    sections: list[str] = []

    # Section A: ML Prediction Context
    sections.append("=== SECTION A: MODEL PREDICTION (NOT CONFIRMED DIAGNOSIS) ===")
    sections.append(f"Target Crop: {ml_context.crop}")
    if ml_context.predicted_disease:
        conf_str = f"{ml_context.confidence:.4f}" if ml_context.confidence is not None else "Unknown"
        sections.append(f"Predicted Disease: {ml_context.predicted_disease} (Model Confidence: {conf_str})")
    else:
        sections.append("Predicted Disease: None (Cultivation / General Management Query)")

    if ml_context.alternative_predictions:
        alt_strs = [
            f"{alt.get('disease')}: {float(alt.get('confidence', 0)):.4f}"
            for alt in ml_context.alternative_predictions[:4]
        ]
        sections.append(f"Model Alternative Predictions: {', '.join(alt_strs)}")
    else:
        sections.append("Model Alternative Predictions: None provided")

    farm = ml_context.farm_context or {}
    farm_details = []
    if farm.get("soil"):
        farm_details.append(f"Soil: {farm['soil']}")
    if farm.get("weather"):
        farm_details.append(f"Weather: {farm['weather']}")
    if farm.get("location"):
        farm_details.append(f"Location: {farm['location']}")
    if farm.get("growth_stage"):
        farm_details.append(f"Stage: {farm['growth_stage']}")
    sections.append(f"Farm Environmental Context: {'; '.join(farm_details) if farm_details else 'None provided'}")
    sections.append("")

    # Section B: Verified Retrieved Evidence
    sections.append("=== SECTION B: VERIFIED RETRIEVED EVIDENCE (GROUND TRUTH ONLY) ===")
    v_status = verified_context.get("status", "unknown")
    sections.append(f"Evidence Validation Status: {v_status}")

    verified_items = list(verified_context.get("verified_evidence") or [])
    if not verified_items:
        sections.append("NO VERIFIED EVIDENCE AVAILABLE. (Knowledge base search yielded insufficient verified facts).")
    else:
        sections.append(f"Found {len(verified_items)} verified evidence items:")
        for i, item in enumerate(verified_items, 1):
            cand_id = item.get("candidate_id", f"item_{i}")
            source = item.get("source", "unknown")
            doc_id = item.get("document_id") or "N/A"
            page = item.get("page")
            page_str = f"Page {page}" if page is not None else "Page N/A"
            content = (item.get("content") or item.get("text") or item.get("fact") or "").strip()
            conflict_flag = " [POTENTIAL CONFLICT DETECTED]" if item.get("potential_conflict") else ""

            sections.append(
                f"[{i}] Candidate ID: {cand_id} | Source: {source} ({page_str}, Doc: {doc_id}){conflict_flag}\n"
                f"    Content: \"{content}\""
            )
    sections.append("")

    # Section C: Conflicts and Uncertainties
    sections.append("=== SECTION C: CONFLICTS AND UNCERTAINTIES ===")
    conflicts = list(verified_context.get("conflicts") or [])
    if conflicts:
        sections.append(f"CRITICAL: {len(conflicts)} potential conflict(s) detected between sources:")
        for c in conflicts:
            sections.append(f"  - Conflict Type: {c.get('conflict_type')}")
            sections.append(f"    Evidence IDs: {c.get('evidence_ids')}")
            sections.append(f"    Reason: {c.get('reason')}")
    else:
        sections.append("No contradictory evidence detected among verified sources.")
    sections.append("")

    # Section D: Required JSON Output Format
    sections.append("=== SECTION D: JSON OUTPUT INSTRUCTIONS ===")
    sections.append(
        "Generate a single JSON object strictly following this format:\n"
        "{\n"
        '  "crop": "<crop name from Section A>",\n'
        '  "predicted_disease": "<predicted disease from Section A or null>",\n'
        '  "confidence": <confidence float from Section A or null>,\n'
        '  "alternative_predictions": [\n'
        '    {"disease": "<disease name>", "confidence": <float>}\n'
        "  ],\n"
        '  "explanation": "<brief summary of condition strictly based on verified evidence, or null>",\n'
        '  "symptoms": ["<symptom 1 from verified evidence>", ...],\n'
        '  "cause": "<pathogen / causal organism from verified evidence, or null>",\n'
        '  "why_it_may_occur": "<environmental link strictly supported by evidence and farm context, or null>",\n'
        '  "treatment": [\n'
        '    {\n'
        '      "treatment": "<treatment description>",\n'
        '      "chemical": "<chemical name or null>",\n'
        '      "dosage": "<dosage if explicitly stated, otherwise \\"Not specified in verified evidence\\">",\n'
        '      "source": "<source document and page>"\n'
        '    }\n'
        "  ],\n"
        '  "prevention": ["<prevention method from verified evidence>", ...],\n'
        '  "crop_management": ["<agronomic practice from verified evidence>", ...],\n'
        '  "uncertainty": "<explicit statement regarding diagnosis certainty, missing data, or conflicts>",\n'
        '  "evidence": [\n'
        '    {\n'
        '      "source": "<source name>",\n'
        '      "document_id": "<doc id>",\n'
        '      "page": <page number or null>,\n'
        '      "content": "<exact or concise evidence excerpt>",\n'
        '      "source_type": ["<vector|bm25|graph>"]\n'
        '    }\n'
        "  ]\n"
        "}"
    )

    return "\n".join(sections)
