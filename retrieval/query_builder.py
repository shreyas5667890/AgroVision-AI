"""
Context-Aware Agricultural Query Builder.

Converts multi-dimensional agricultural context (current crop, recommended crop,
YOLOv8 disease predictions, soil, weather, location, season, growth stage,
and user question) into targeted retrieval queries for ChromaDB and BM25.
"""

from __future__ import annotations

import re
from typing import Any

# Canonical crop aliases to ensure retrieval filters match knowledge base keys
CROP_ALIASES: dict[str, str] = {
    "maize": "corn",
    "tapioca": "cassava",
    "chilli": "chili",
    "capsicum": "chili",
    "bellpepper": "chili",
    "pepper bell": "chili",
}


def normalize_crop(crop_name: str | None) -> str | None:
    """Normalize crop name to canonical lowercase representation."""
    if not crop_name:
        return None
    cleaned = crop_name.strip().lower()
    return CROP_ALIASES.get(cleaned, cleaned)


def parse_disease_label(raw_label: str) -> tuple[str, str]:
    """
    Parse YOLOv8 / PlantVillage classification labels into clean (crop, disease).

    Handles delimiters:
    - 'Tomato___Early_blight' -> ('Tomato', 'Early blight')
    - 'Corn_(maize)___Common_rust_' -> ('Corn', 'Common rust')
    - 'Pepper__bell___Bacterial_spot' -> ('Pepper bell', 'Bacterial spot')
    - 'Apple___Apple_scab' -> ('Apple', 'Apple scab')
    - 'Tomato___healthy' -> ('Tomato', 'healthy')
    - 'Early blight' -> ('unknown', 'Early blight')
    """
    if not raw_label:
        return "unknown", "unknown"

    cleaned = raw_label.strip()

    if "___" in cleaned:
        raw_crop, raw_disease = cleaned.split("___", 1)
    elif " — " in cleaned:
        raw_crop, raw_disease = cleaned.split(" — ", 1)
    else:
        # No delimiter: treat as condition name without crop prefix
        return "unknown", cleaned.replace("_", " ").strip().capitalize()

    # Clean crop name
    clean_crop = raw_crop.replace("__", " ").replace("_", " ").strip()
    if "corn" in clean_crop.lower() and "maize" in clean_crop.lower():
        crop = "Corn"
    elif "pepper" in clean_crop.lower() and "bell" in clean_crop.lower():
        crop = "Pepper bell"
    else:
        crop = clean_crop.capitalize()

    # Clean disease name
    clean_disease = raw_disease.replace("_", " ").strip()
    # Normalize double spaces and capitalization
    clean_disease = re.sub(r"\s+", " ", clean_disease)
    disease = clean_disease.capitalize() if clean_disease else "unknown"

    return crop, disease


def infer_query_intent(
    user_question: str | None = None,
    disease: str | None = None,
    has_crop_recommendation: bool = False,
) -> str:
    """Infer the primary retrieval intent from context and user inquiry."""
    if user_question:
        q_lower = user_question.lower()
        if any(w in q_lower for w in ["symptom", "identify", "look like", "sign"]):
            return "disease_symptoms"
        if any(w in q_lower for w in ["treat", "cure", "spray", "fungicide", "pesticide", "chemical", "control"]):
            return "disease_treatment"
        if any(w in q_lower for w in ["prevent", "avoid", "protect", "cultural"]):
            return "disease_prevention"
        if any(w in q_lower for w in ["fertiliz", "nutrient", "npk", "urea", "compost"]):
            return "nutrient_management"
        if any(w in q_lower for w in ["water", "irrigat", "rain"]):
            return "irrigation_management"
        if any(w in q_lower for w in ["cultivat", "grow", "plant", "suitab", "yield"]):
            return "crop_cultivation"

    if disease and disease.lower() not in {"healthy", "unknown"}:
        return "disease_treatment_and_management"

    if has_crop_recommendation:
        return "crop_cultivation"

    return "general_agricultural_guidance"


def build_context_aware_query(payload: dict[str, Any]) -> dict[str, Any]:
    """
    Build a structured, context-aware query bundle from agricultural inputs.

    Strictly preserves the distinction between:
    - current_crop: standing crop affected by symptoms/disease
    - recommended_crop: alternative or optimal crop suggested by ML model
    """
    # 1. Normalize Disease Predictions
    raw_disease_preds = payload.get("disease_predictions", [])
    normalized_preds: list[dict[str, Any]] = []

    # Check if a single detected_disease or raw label was passed directly
    if not raw_disease_preds and payload.get("detected_disease"):
        raw_disease_preds = [{"disease": payload["detected_disease"], "confidence": payload.get("confidence", 1.0)}]
    elif not raw_disease_preds and payload.get("predicted_disease"):
        raw_disease_preds = [{"disease": payload["predicted_disease"], "confidence": payload.get("confidence", 1.0)}]

    for pred in raw_disease_preds:
        raw_lbl = pred.get("disease") or pred.get("label") or ""
        crop_part, dis_part = parse_disease_label(raw_lbl)
        conf = round(float(pred.get("confidence", 0.0)), 4)
        normalized_preds.append(
            {
                "raw_label": raw_lbl,
                "crop": crop_part,
                "disease": dis_part,
                "confidence": conf,
            }
        )

    # 2. Resolve current_crop vs recommended_crop
    explicit_current = payload.get("current_crop")
    explicit_recommended = payload.get("recommended_crop")
    legacy_crop = payload.get("crop")

    # If current_crop not supplied, infer from top disease prediction if available
    inferred_crop = normalized_preds[0]["crop"] if (normalized_preds and normalized_preds[0]["crop"] != "unknown") else None
    current_crop = explicit_current or inferred_crop

    # Resolve recommended_crop (prioritizing explicit_recommended, then legacy crop field if crop recommendation context)
    if explicit_recommended:
        recommended_crop = explicit_recommended
    elif legacy_crop and not normalized_preds:
        # Legacy payload from crop recommendation
        recommended_crop = legacy_crop
    else:
        recommended_crop = None

    # Primary disease from top prediction
    primary_disease = None
    if normalized_preds:
        primary_disease = normalized_preds[0]["disease"]
    elif payload.get("detected_disease"):
        _, parsed_d = parse_disease_label(payload["detected_disease"])
        primary_disease = parsed_d

    # 3. Extract Farm Context (Never fabricate missing values)
    soil = payload.get("soil") or {}
    weather = payload.get("weather") or {}
    location = payload.get("location") or None
    season = payload.get("season") or None
    growth_stage = payload.get("growth_stage") or None
    user_question = payload.get("user_question") or None
    alternatives = payload.get("top_alternatives") or payload.get("alternatives") or []
    important_features = payload.get("important_features") or []
    confidence = payload.get("confidence", 0.0)

    # Format summaries if available
    soil_summary = ", ".join(f"{k}={v}" for k, v in soil.items()) if soil else None
    weather_summary = ", ".join(f"{k}={v}" for k, v in weather.items()) if weather else None

    # Detect high humidity / high rainfall conditions
    weather_stress = []
    if isinstance(weather, dict):
        if weather.get("humidity", 0) and float(weather["humidity"]) >= 70:
            weather_stress.append("high humidity")
        if weather.get("rainfall", 0) and float(weather["rainfall"]) >= 150:
            weather_stress.append("heavy rainfall")
        if weather.get("temperature", 0) and float(weather["temperature"]) >= 35:
            weather_stress.append("high heat")
    stress_text = f" under {', '.join(weather_stress)}" if weather_stress else ""

    # 4. Infer Intent
    intent = infer_query_intent(
        user_question=user_question,
        disease=primary_disease,
        has_crop_recommendation=bool(recommended_crop),
    )

    # 5. Formulate Primary Retrieval Query (Dual ChromaDB + BM25 optimized)
    is_disease_query = bool(primary_disease and primary_disease.lower() not in {"healthy", "unknown"})

    if is_disease_query:
        # STRICT RULE: Disease query strictly uses current_crop + primary_disease, NEVER recommended_crop!
        crop_prefix = f"{current_crop.title()} " if current_crop else ""
        query_parts = [f"{crop_prefix}{primary_disease}"]

        # Include differential diagnosis if second candidate has notable confidence
        if len(normalized_preds) > 1 and normalized_preds[1]["confidence"] >= 0.15:
            alt = normalized_preds[1]
            if alt["disease"] != primary_disease:
                query_parts.append(f"(alternative: {alt['disease']})")

        if stress_text:
            query_parts.append(stress_text)

        if user_question:
            clean_q = user_question.strip().rstrip("?.")
            query_parts.append(f"— {clean_q}. Symptoms, causes, chemical and biological control, cultural practices.")
        else:
            query_parts.append("symptoms, causes, chemical and biological control, preventive management practices.")

        primary_query = " ".join(query_parts)
        retrieval_crop = normalize_crop(current_crop)

        # Build targeted disease follow-ups
        follow_up_queries = [
            f"What are the diagnostic symptoms and causes of {crop_prefix}{primary_disease}?",
            f"What chemical fungicides/bactericides and biological controls are recommended for {crop_prefix}{primary_disease}?",
            f"What cultural sanitation and preventive field practices reduce {crop_prefix}{primary_disease} risks{stress_text}?",
        ]
        if recommended_crop and recommended_crop.lower() != (current_crop or "").lower():
            follow_up_queries.append(
                f"Agronomic evaluation of crop rotation with {recommended_crop.title()} to break disease cycle."
            )

    elif recommended_crop:
        # Crop cultivation / recommendation query
        crop_title = recommended_crop.title()
        query_parts = [f"Provide practical cultivation guidance and crop management for {crop_title}"]

        if weather_summary:
            query_parts.append(f"under weather conditions ({weather_summary})")
        if soil_summary:
            query_parts.append(f"with soil parameters ({soil_summary})")
        if season:
            query_parts.append(f"in {season} season")
        if location:
            query_parts.append(f"for {location} region")

        if user_question:
            query_parts.append(f"— {user_question.strip()}")
        else:
            query_parts.append("including optimal nutrient management, irrigation schedule, and pest prevention.")

        primary_query = " ".join(query_parts)
        retrieval_crop = normalize_crop(recommended_crop)

        alt_text = ", ".join(alternatives) if alternatives else "none"
        follow_up_queries = [
            f"What are the optimal soil preparation and nutrient management practices for {crop_title}?",
            f"What irrigation and water management schedule suits {crop_title} under current climate conditions?",
            f"What are common pest and disease risks for {crop_title} and how to prevent them?",
            f"Compare agronomic requirements of {crop_title} against alternative crops: {alt_text}.",
        ]

    else:
        # Fallback query when only partial or general context is available
        query_subject = (current_crop or user_question or "agricultural management").strip()
        primary_query = f"Agricultural management and crop protection guidance for {query_subject}."
        retrieval_crop = normalize_crop(current_crop)
        follow_up_queries = [
            f"Best management practices for {query_subject}.",
            "Pest and disease prevention guidelines.",
        ]

    # Clean up whitespace
    primary_query = re.sub(r"\s+", " ", primary_query).strip()

    # 6. Structured Context & Retrieval Filters
    retrieval_filters = {
        "crop": retrieval_crop,
        "intent": intent,
    }
    if is_disease_query and current_crop:
        retrieval_filters["knowledge_base_section"] = f"data/knowledge_base/Crops/{current_crop.title()}"
    elif recommended_crop:
        retrieval_filters["knowledge_base_section"] = f"data/knowledge_base/Crops/{recommended_crop.title()}"

    structured_context = {
        "current_crop": current_crop,
        "recommended_crop": recommended_crop,
        "primary_disease": primary_disease,
        "disease_predictions": normalized_preds,
        "soil": soil if soil else None,
        "weather": weather if weather else None,
        "location": location,
        "season": season,
        "growth_stage": growth_stage,
        "user_question": user_question,
        "confidence": confidence,
        "alternatives": alternatives,
        "important_features": important_features,
    }

    # 7. Backward-Compatible Response Format
    return {
        "primary_query": primary_query,
        "follow_up_queries": follow_up_queries,
        "retrieval_filters": retrieval_filters,
        "intent": intent,
        "structured_context": structured_context,
        # Legacy fields for backward compatibility with existing frontend
        "context": {
            "current_crop": current_crop,
            "recommended_crop": recommended_crop or current_crop or "unknown",
            "confidence": confidence,
            "alternatives": alternatives,
            "soil": soil,
            "weather": weather,
            "important_features": important_features,
            "primary_disease": primary_disease,
        },
        "source": "context_aware_query_builder",
    }


def build_agricultural_query(ml_payload: dict[str, Any]) -> dict[str, Any]:
    """
    Backward-compatible entry point that delegates to build_context_aware_query.
    Preserves original function signature for existing API and tests.
    """
    return build_context_aware_query(ml_payload)
