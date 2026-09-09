"""End-to-end integration tests for the automated Soil Report + Weather recommendation pipeline."""

from __future__ import annotations

import io
import fitz
import pytest

from app import app
from ml.predict import get_crop_service


def create_mock_pdf() -> io.BytesIO:
    """Create a sample Soil Health Card in-memory PDF."""
    doc = fitz.open()
    page = doc.new_page()
    text = """
    MAHARASHTRA KRISHI VIGYAN KENDRA
    SOIL HEALTH CARD
    
    Nutrient Analysis:
    Available Nitrogen (N) = 90.0 kg/ha
    Available Phosphorus (P) = 42.0 kg/ha
    Available Potassium (K) = 43.0 kg/ha
    pH = 6.50
    Organic Carbon = 1.03 %
    Electrical Conductivity = 430 uS/cm
    """
    page.insert_text((50, 80), text, fontsize=12)
    pdf_bytes = doc.tobytes()
    doc.close()
    return io.BytesIO(pdf_bytes)


@pytest.fixture
def client():
    app.config["TESTING"] = True
    with app.test_client() as test_client:
        yield test_client


def test_api_soil_extract_endpoint(client):
    pdf_buffer = create_mock_pdf()
    data = {
        "soil_report": (pdf_buffer, "soil_report.pdf", "application/pdf"),
    }
    resp = client.post("/api/soil-report/extract", data=data, content_type="multipart/form-data")
    assert resp.status_code == 200
    res = resp.get_json()
    assert res["success"] is True
    assert res["is_valid"] is True
    assert res["extracted_soil_data"]["N"] == 90.0
    assert res["extracted_soil_data"]["P"] == 42.0
    assert res["extracted_soil_data"]["K"] == 43.0
    assert res["extracted_soil_data"]["ph"] == 6.5


def test_api_location_search_endpoint(client):
    resp = client.get("/api/location/search?q=Pune")
    assert resp.status_code == 200
    res = resp.get_json()
    assert res["success"] is True
    assert len(res["locations"]) > 0
    assert "Pune" in res["locations"][0]["name"]


def test_api_weather_fetch_endpoint(client):
    resp = client.post(
        "/api/weather/fetch",
        json={"latitude": 18.5204, "longitude": 73.8567},
    )
    assert resp.status_code == 200
    res = resp.get_json()
    assert res["success"] is True
    assert "weather_features" in res
    assert "temperature" in res["weather_features"]
    assert "rainfall" in res["weather_features"]


def test_api_recommend_crop_with_pdf_and_location(client):
    service = get_crop_service()
    if not service.is_available:
        pytest.skip("Crop model not available")

    pdf_buffer = create_mock_pdf()
    data = {
        "soil_report": (pdf_buffer, "soil_report.pdf", "application/pdf"),
        "latitude": "18.5204",
        "longitude": "73.8567",
    }
    resp = client.post("/api/crop-recommendation/recommend", data=data, content_type="multipart/form-data")
    assert resp.status_code == 200
    res = resp.get_json()
    assert res["success"] is True
    assert "prediction" in res
    assert "recommended_crop" in res["prediction"]
    assert res["prediction"]["confidence"] > 0
    assert "soil_data" in res
    assert "weather_data" in res
    assert "model_features" in res
    assert len(res["model_features"]) == 20


def test_api_recommend_alias_endpoint(client):
    service = get_crop_service()
    if not service.is_available:
        pytest.skip("Crop model not available")

    payload = {
        "soil_data": {
            "N": 90.0,
            "P": 42.0,
            "K": 43.0,
            "ph": 6.5,
            "organic_carbon_g_kg": 10.3,
            "electrical_conductivity_dS_m": 0.43,
        },
        "latitude": 18.5204,
        "longitude": 73.8567,
    }
    resp = client.post("/api/recommend", json=payload)
    assert resp.status_code == 200
    res = resp.get_json()
    assert res["success"] is True
    assert isinstance(res["prediction"]["recommended_crop"], str)
    assert len(res["prediction"]["recommended_crop"]) > 0
    assert res["prediction"]["confidence"] > 0
