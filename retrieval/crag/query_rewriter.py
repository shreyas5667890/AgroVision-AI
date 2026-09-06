"""
Query Rewriter for Corrective RAG (CRAG).

Generates intent-preserving, context-enriched query rewrites when initial retrieval
is deemed insufficient by the Relevance Checker.
"""

from __future__ import annotations

import logging
import re
from typing import Any

from retrieval.query_builder import (
    build_context_aware_query,
    infer_query_intent,
    normalize_crop,
    parse_disease_label,
)

logger = logging.getLogger("AgroVision.Retrieval.CRAG.QueryRewriter")

# Deterministic domain term expansions by intent
INTENT_EXPANSIONS: dict[str, str] = {
    "disease_treatment": "chemical fungicides, biological control, spray dosage, and disease management",
    "disease_treatment_and_management": "recommended fungicides, chemical spray schedule, dosage, and disease control measures",
    "disease_symptoms": "diagnostic symptoms, leaf spots, lesions, pathogen signs, and early detection",
    "disease_prevention": "preventive cultural practices, seed treatment, crop rotation, and field sanitation",
    "crop_cultivation": "optimal soil suitability, climatic requirements, planting guidelines, and crop management",
    "nutrient_management": "NPK fertilizer recommendation, application rate, and soil nutrient management",
    "irrigation_management": "irrigation schedule, water requirements, and moisture management",
    "general_agricultural_guidance": "integrated pest management, crop health, and agronomic guidelines",
}


class QueryRewriter:
    """
    Constructs context-aware, intent-preserving query rewrites using verified context.
    """

    def rewrite(
        self,
        current_query: str,
        context: dict[str, Any] | None = None,
        relevance_reason: str = "",
    ) -> tuple[str, str]:
        """
        Rewrite query to improve retrieval while strictly preserving intent and facts.

        Args:
            current_query: Current query string that produced insufficient evidence.
            context: Available structured agricultural context.
            relevance_reason: Explanation of why current retrieval was insufficient.

        Returns:
            (rewritten_query, rewrite_reason)
        """
        ctx = context or {}

        # 1. Resolve crop and disease context
        crop = normalize_crop(ctx.get("current_crop") or ctx.get("crop"))
        recommended_crop = normalize_crop(ctx.get("recommended_crop"))
        primary_disease = ctx.get("primary_disease") or ctx.get("disease")

        # Resolve disease from predictions if not explicit
        if not primary_disease:
            preds = ctx.get("normalized_disease_predictions") or ctx.get("disease_predictions") or []
            if preds and isinstance(preds[0], dict):
                primary_disease = preds[0].get("disease")
                if not crop and preds[0].get("crop") and preds[0].get("crop") != "unknown":
                    crop = normalize_crop(preds[0].get("crop"))

        # 2. Resolve intent
        intent = ctx.get("intent")
        if not intent:
            intent = infer_query_intent(
                user_question=current_query,
                disease=primary_disease,
                has_crop_recommendation=bool(recommended_crop),
            )

        # 3. Construct targeted rewrite elements
        parts: list[str] = []

        # Target crop: strictly current_crop for disease/treatment, or recommended_crop for cultivation
        target_crop = crop if (crop and crop != "unknown") else (recommended_crop if intent == "crop_cultivation" else None)
        if target_crop:
            parts.append(target_crop.title())

        # Target disease: strictly included if valid disease
        if primary_disease and str(primary_disease).lower() not in {"healthy", "unknown", "none"}:
            parts.append(str(primary_disease).title())

        # Add intent-specific expansion terms
        expansion = INTENT_EXPANSIONS.get(intent, "management practices and protection")
        parts.append(expansion)

        # Incorporate verified farm context (ONLY if explicitly present in context)
        weather = ctx.get("weather")
        if isinstance(weather, dict):
            humidity = weather.get("humidity")
            rainfall = weather.get("rainfall")
            if humidity and float(humidity) >= 75:
                parts.append("under high humidity conditions")
            elif rainfall and float(rainfall) > 50:
                parts.append("under heavy rainfall conditions")

        soil = ctx.get("soil")
        if isinstance(soil, dict) and any(w in current_query.lower() for w in ["soil", "fertiliz", "npk"]):
            soil_desc = []
            if soil.get("ph"):
                soil_desc.append(f"pH {soil['ph']}")
            if soil.get("soil_type"):
                soil_desc.append(str(soil["soil_type"]))
            if soil_desc:
                parts.append(f"for {', '.join(soil_desc)} soil")

        # User question core concepts if not already represented
        user_q = ctx.get("user_question") or current_query
        user_clean = re.sub(r"[?!.,]", "", user_q).strip()
        tokens = [w for w in user_clean.split() if len(w) > 3 and w.lower() not in {"what", "this", "that", "how", "give", "tell"}]
        core_tokens = [w for w in tokens if w.lower() not in " ".join(parts).lower()]
        if core_tokens:
            parts.append(f"({ ' '.join(core_tokens[:3]) })")

        rewritten = " ".join(parts).strip()
        rewritten = re.sub(r"\s+", " ", rewritten)

        # If rewrite is identical to current query or empty, construct fallback from query builder
        if not rewritten or rewritten.lower() == current_query.strip().lower():
            try:
                bundle = build_context_aware_query({"user_question": current_query, **ctx})
                rewritten = bundle.get("primary_query") or current_query
            except Exception as exc:
                logger.debug(f"QueryBuilder fallback in rewriter failed: {exc}")
                rewritten = current_query

        if rewritten.lower() == current_query.strip().lower():
            return current_query, "Query cannot be expanded further with current context."

        reason = (
            f"Rewrote query to explicitly align with crop='{target_crop}', "
            f"disease='{primary_disease}', and intent='{intent}'."
        )
        return rewritten, reason
