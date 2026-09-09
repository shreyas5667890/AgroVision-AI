"""Unified feature construction and validation pipeline for crop recommendation."""

from __future__ import annotations

import math
from typing import Any

from ml.constants import FEATURE_COLUMNS


def calculate_derived_features(n: float, p: float, k: float) -> dict[str, float]:
    """
    Compute synthetic/derived features using the exact equations from dataset training.
    
    Equations:
    1. total_npk = N + P + K
    2. npk_balance_index = round((N + P + K) / 3.0, 2)
    3. soil_fertility_index = round(0.45 * (N / 140.0) + 0.25 * (P / 145.0) + 0.30 * (K / 205.0), 3)
    """
    total_npk = round(float(n + p + k), 2)
    npk_balance_index = round(float((n + p + k) / 3.0), 2)
    soil_fertility_index = round(
        float(0.45 * (n / 140.0) + 0.25 * (p / 145.0) + 0.30 * (k / 205.0)), 3
    )

    return {
        "total_npk": total_npk,
        "npk_balance_index": npk_balance_index,
        "soil_fertility_index": soil_fertility_index,
    }


def validate_model_features(features: dict[str, Any]) -> tuple[dict[str, float], list[str]]:
    """
    Validate that all required model features exist, are numeric and within physically valid bounds.
    Does NOT reject soil inputs based on artificial agricultural standard ranges.
    """
    cleaned: dict[str, float] = {}
    errors: list[str] = []

    for col in FEATURE_COLUMNS:
        if col not in features:
            errors.append(f"Missing required model feature: {col}")
            continue

        raw = features[col]
        if raw is None or (isinstance(raw, str) and not raw.strip()):
            errors.append(f"Missing required model feature: {col}")
            continue

        try:
            val = float(raw)
            if math.isnan(val) or math.isinf(val):
                errors.append(f"Feature {col} must be a valid finite number.")
                continue
        except (ValueError, TypeError):
            errors.append(f"Feature {col} must be numeric.")
            continue

        # Basic physical sanity checks
        if col in {"N", "P", "K", "rainfall", "humidity", "organic_carbon_g_kg", "electrical_conductivity_dS_m", "soil_moisture_pct"}:
            if val < 0:
                errors.append(f"Feature {col} cannot be negative.")

        if col == "ph" and (val < 0.0 or val > 14.0):
            errors.append("Soil pH must be on the standard pH scale [0.0, 14.0].")

        cleaned[col] = val

    return cleaned, errors


def build_model_features(
    soil_data: dict[str, Any],
    weather_data: dict[str, Any],
) -> tuple[dict[str, float], list[str]]:
    """
    Combine extracted soil parameters with Open-Meteo weather parameters,
    calculate derived metrics, and construct the exact 20-feature input vector.
    
    Returns:
        (feature_vector_dict, validation_errors)
    """
    merged: dict[str, Any] = {}

    # 1. Base Soil Nutrients
    for key in ["N", "P", "K", "ph", "organic_carbon_g_kg", "electrical_conductivity_dS_m"]:
        if key in soil_data and soil_data[key] is not None:
            merged[key] = soil_data[key]

    # Baseline defaults for optional soil parameters if absent
    if "organic_carbon_g_kg" not in merged:
        merged["organic_carbon_g_kg"] = 9.1
    if "electrical_conductivity_dS_m" not in merged:
        merged["electrical_conductivity_dS_m"] = 0.40

    # 2. Weather & Environmental Parameters
    weather_keys = [
        "temperature",
        "humidity",
        "rainfall",
        "temperature_min_c",
        "temperature_max_c",
        "wind_speed_m_s",
        "solar_radiation_MJ_m2_day",
        "vpd_kPa",
        "reference_et0_mm_day",
    ]
    for key in weather_keys:
        if key in weather_data and weather_data[key] is not None:
            merged[key] = weather_data[key]

    # 3. Dual-source parameters (Soil report takes precedence; fallback to Open-Meteo)
    merged["soil_moisture_pct"] = (
        soil_data.get("soil_moisture_pct")
        if soil_data.get("soil_moisture_pct") is not None
        else weather_data.get("soil_moisture_pct", 22.5)
    )

    merged["soil_temperature_c"] = (
        soil_data.get("soil_temperature_c")
        if soil_data.get("soil_temperature_c") is not None
        else weather_data.get("soil_temperature_c", merged.get("temperature", 25.0) - 1.2)
    )

    # 4. Calculate Derived Features
    if "N" in merged and "P" in merged and "K" in merged:
        try:
            n_val = float(merged["N"])
            p_val = float(merged["P"])
            k_val = float(merged["K"])
            derived = calculate_derived_features(n_val, p_val, k_val)
            merged.update(derived)
        except (ValueError, TypeError):
            pass

    # 5. Arrange into exact FEATURE_COLUMNS order and validate compatibility
    cleaned, errors = validate_model_features(merged)

    ordered_features: dict[str, float] = {}
    for col in FEATURE_COLUMNS:
        if col in cleaned:
            ordered_features[col] = cleaned[col]

    return ordered_features, errors
