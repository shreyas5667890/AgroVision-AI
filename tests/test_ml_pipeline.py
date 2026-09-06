"""Tests for crop recommendation ML pipeline and API."""

from __future__ import annotations

import json
from unittest.mock import patch

import pytest

from ml.data_loader import load_raw_dataset, prepare_features
from ml.predict import CropRecommendationService
from ml.validation import validate_input
from retrieval.query_builder import build_agricultural_query


VALID_INPUT = {
    "N": 90,
    "P": 42,
    "K": 43,
    "temperature": 25.5,
    "humidity": 80,
    "ph": 6.5,
    "rainfall": 200,
    "soil_moisture_pct": 29.4,
    "organic_carbon_g_kg": 10.3,
    "electrical_conductivity_dS_m": 0.43,
    "soil_temperature_c": 20.4,
    "temperature_min_c": 16.1,
    "temperature_max_c": 26.3,
    "wind_speed_m_s": 3.1,
    "solar_radiation_MJ_m2_day": 15.7,
    "vpd_kPa": 0.43,
    "reference_et0_mm_day": 4.8,
    "total_npk": 175,
    "npk_balance_index": 58.3,
    "soil_fertility_index": 0.425,
}


def test_dataset_loading():
    df = load_raw_dataset()
    assert len(df) == 2200
    x, y = prepare_features(df)
    assert x.shape[1] == 20
    assert y.nunique() == 22


def test_valid_input():
    cleaned, errors = validate_input(VALID_INPUT)
    assert not errors
    assert len(cleaned) == 20


def test_missing_field():
    payload = VALID_INPUT.copy()
    del payload["N"]
    _, errors = validate_input(payload)
    assert any("Missing required field: N" in err for err in errors)


def test_negative_value():
    payload = VALID_INPUT.copy()
    payload["N"] = -5
    _, errors = validate_input(payload)
    assert any("cannot be negative" in err for err in errors)


def test_out_of_range_value():
    payload = VALID_INPUT.copy()
    payload["ph"] = 15
    _, errors = validate_input(payload)
    assert any("above maximum" in err for err in errors)


def test_query_builder_integration():
    ml_payload = {
        "crop": "rice",
        "confidence": 0.87,
        "top_alternatives": ["maize", "cotton"],
        "soil": {"nitrogen": 90, "phosphorus": 42, "potassium": 43, "ph": 6.5},
        "weather": {"temperature": 25.5, "humidity": 80, "rainfall": 200},
        "important_features": ["rainfall", "N", "ph"],
    }
    bundle = build_agricultural_query(ml_payload)
    assert "rice" in bundle["primary_query"].lower()
    assert bundle["context"]["recommended_crop"] == "rice"
    assert len(bundle["follow_up_queries"]) >= 2


def test_model_unavailable():
    service = CropRecommendationService(
        model_path=__import__("pathlib").Path("missing_model.pkl"),
        preprocessor_path=__import__("pathlib").Path("missing_preprocessor.pkl"),
        metadata_path=__import__("pathlib").Path("missing_metadata.json"),
        label_encoder_path=__import__("pathlib").Path("missing_label_encoder.pkl"),
    )
    assert not service.is_available


@pytest.fixture
def client():
    from app import app

    app.config["TESTING"] = True
    with app.test_client() as test_client:
        yield test_client


def test_api_health(client):
    response = client.get("/api/health")
    assert response.status_code == 200
    data = response.get_json()
    assert data["status"] == "ok"


def test_api_missing_field(client):
    payload = VALID_INPUT.copy()
    del payload["rainfall"]
    response = client.post("/api/crop-recommendation/predict", json=payload)
    assert response.status_code == 400
    data = response.get_json()
    assert data["success"] is False


def test_api_model_unavailable(client):
    with patch("app.get_crop_service") as mock_service:
        instance = mock_service.return_value
        instance.is_available = False
        response = client.post("/api/crop-recommendation/predict", json=VALID_INPUT)
        assert response.status_code == 503


def test_api_valid_prediction_if_model_exists(client):
    service = CropRecommendationService()
    if not service.is_available:
        pytest.skip("Trained model not available")
    response = client.post("/api/crop-recommendation/predict", json=VALID_INPUT)
    assert response.status_code == 200
    data = response.get_json()
    assert data["success"] is True
    assert "recommended_crop" in data["prediction"]
    assert len(data["prediction"]["top_recommendations"]) == 3
