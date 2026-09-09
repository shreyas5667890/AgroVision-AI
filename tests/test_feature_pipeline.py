"""Tests for feature construction, derived feature consistency, and model compatibility."""

from __future__ import annotations

import pytest

from ml.constants import FEATURE_COLUMNS
from ml.feature_pipeline import build_model_features, calculate_derived_features
from ml.predict import get_crop_service


def test_derived_feature_formulas():
    n, p, k = 90.0, 42.0, 43.0
    derived = calculate_derived_features(n, p, k)

    # Formula 1: total_npk = N + P + K = 175.0
    assert derived["total_npk"] == 175.0

    # Formula 2: npk_balance_index = (N + P + K) / 3 = 58.33
    assert derived["npk_balance_index"] == 58.33

    # Formula 3: soil_fertility_index = 0.45*(90/140) + 0.25*(42/145) + 0.30*(43/205) = 0.425
    assert derived["soil_fertility_index"] == 0.425


def test_build_model_features_order_and_completeness():
    soil_data = {
        "N": 90.0,
        "P": 42.0,
        "K": 43.0,
        "ph": 6.5,
        "organic_carbon_g_kg": 10.3,
        "electrical_conductivity_dS_m": 0.43,
    }
    weather_data = {
        "temperature": 25.5,
        "humidity": 80.0,
        "rainfall": 200.0,
        "temperature_min_c": 16.1,
        "temperature_max_c": 26.3,
        "wind_speed_m_s": 3.1,
        "solar_radiation_MJ_m2_day": 15.7,
        "vpd_kPa": 0.43,
        "reference_et0_mm_day": 4.8,
        "soil_moisture_pct": 29.4,
        "soil_temperature_c": 20.4,
    }

    features, errors = build_model_features(soil_data, weather_data)
    assert not errors

    # Verify exact 20-feature schema matching FEATURE_COLUMNS
    assert list(features.keys()) == FEATURE_COLUMNS
    assert len(features) == 20

    # Verify derived features are automatically computed
    assert features["total_npk"] == 175.0
    assert features["npk_balance_index"] == 58.33
    assert features["soil_fertility_index"] == 0.425


def test_model_prediction_with_automated_features():
    service = get_crop_service()
    if not service.is_available:
        pytest.skip("Crop recommendation model not found")

    soil_data = {
        "N": 90.0,
        "P": 42.0,
        "K": 43.0,
        "ph": 6.5,
        "organic_carbon_g_kg": 10.3,
        "electrical_conductivity_dS_m": 0.43,
    }
    weather_data = {
        "temperature": 25.5,
        "humidity": 80.0,
        "rainfall": 200.0,
        "temperature_min_c": 16.1,
        "temperature_max_c": 26.3,
        "wind_speed_m_s": 3.1,
        "solar_radiation_MJ_m2_day": 15.7,
        "vpd_kPa": 0.43,
        "reference_et0_mm_day": 4.8,
        "soil_moisture_pct": 29.4,
        "soil_temperature_c": 20.4,
    }

    features, _ = build_model_features(soil_data, weather_data)
    result = service.predict(features)

    assert "recommended_crop" in result
    assert "confidence" in result
    assert "suitability_score" in result
    assert result["suitability_score"] > 0
    assert len(result["top_recommendations"]) == 3
    assert result["recommended_crop"] == "rice"
