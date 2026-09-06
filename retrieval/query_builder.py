"""Query Builder — converts ML output into RAG-ready agricultural queries."""

from __future__ import annotations

from typing import Any


def build_agricultural_query(ml_payload: dict[str, Any]) -> dict[str, Any]:
    """
    Transform structured ML output into a query for the knowledge/RAG system.

    This module is the integration point between the LEFT SIDE (ML pipeline)
    and the RIGHT SIDE (RAG / knowledge retrieval).
    """
    crop = ml_payload.get("crop", "unknown crop")
    confidence = ml_payload.get("confidence", 0.0)
    confidence_pct = round(float(confidence) * 100, 1)
    alternatives = ml_payload.get("top_alternatives", [])
    soil = ml_payload.get("soil", {})
    weather = ml_payload.get("weather", {})
    important_features = ml_payload.get("important_features", [])

    soil_summary = ", ".join(f"{key}={value}" for key, value in soil.items()) or "not provided"
    weather_summary = ", ".join(f"{key}={value}" for key, value in weather.items()) or "not provided"
    alt_text = ", ".join(alternatives) if alternatives else "none"

    primary_query = (
        f"Provide practical cultivation guidance for {crop.title()} given the following "
        f"field conditions. Model confidence: {confidence_pct}%. "
        f"Soil parameters: {soil_summary}. "
        f"Weather/environment: {weather_summary}. "
        f"Key influencing factors: {', '.join(important_features) if important_features else 'not available'}. "
        f"Also briefly compare with alternative crops: {alt_text}."
    )

    follow_up_queries = [
        f"What are the optimal soil preparation and nutrient management practices for {crop}?",
        f"What irrigation schedule suits {crop} under humidity {weather.get('humidity', 'N/A')} "
        f"and rainfall {weather.get('rainfall', 'N/A')} mm?",
        f"What are common pest and disease risks for {crop} in these environmental conditions?",
    ]

    retrieval_filters = {
        "crop": crop,
        "knowledge_base_section": f"data/knowledge_base/Crops/{crop.title()}",
    }

    return {
        "primary_query": primary_query,
        "follow_up_queries": follow_up_queries,
        "retrieval_filters": retrieval_filters,
        "context": {
            "recommended_crop": crop,
            "confidence": confidence,
            "alternatives": alternatives,
            "soil": soil,
            "weather": weather,
            "important_features": important_features,
        },
        "source": "crop_recommendation_ml_pipeline",
    }
