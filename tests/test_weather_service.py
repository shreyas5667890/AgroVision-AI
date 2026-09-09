"""Tests for Open-Meteo weather service and location search."""

from __future__ import annotations

import pytest

from ml.weather_service import WeatherService, get_weather_service


# Test coordinates across diverse agricultural regions in Maharashtra
CITIES = [
    {"name": "Mumbai", "lat": 19.0760, "lon": 72.8777},
    {"name": "Pune", "lat": 18.5204, "lon": 73.8567},
    {"name": "Nashik", "lat": 19.9975, "lon": 73.7898},
    {"name": "Nagpur", "lat": 21.1458, "lon": 79.0882},
]


@pytest.mark.parametrize("city", CITIES)
def test_openmeteo_live_fetch(city):
    service = get_weather_service()
    result = service.fetch_weather_parameters(city["lat"], city["lon"])

    assert result["success"] is True
    assert "weather_features" in result
    wf = result["weather_features"]

    # Verify all 10 required environmental variables are present
    required_keys = [
        "temperature",
        "humidity",
        "rainfall",
        "temperature_min_c",
        "temperature_max_c",
        "wind_speed_m_s",
        "solar_radiation_MJ_m2_day",
        "vpd_kPa",
        "reference_et0_mm_day",
        "soil_moisture_pct",
        "soil_temperature_c",
    ]
    for key in required_keys:
        assert key in wf, f"Missing key {key}"
        assert isinstance(wf[key], (int, float)), f"Key {key} must be numeric"

    # Validate reasonable physical bounds
    assert 5.0 <= wf["temperature"] <= 50.0
    assert 10.0 <= wf["humidity"] <= 100.0
    assert 20.0 <= wf["rainfall"] <= 300.0
    assert wf["temperature_min_c"] <= wf["temperature_max_c"]
    assert 0.3 <= wf["wind_speed_m_s"] <= 15.0
    assert 5.0 <= wf["solar_radiation_MJ_m2_day"] <= 35.0
    assert 0.01 <= wf["vpd_kPa"] <= 5.0
    assert 1.0 <= wf["reference_et0_mm_day"] <= 10.0


def test_geocoding_location_search():
    service = get_weather_service()
    results = service.search_location("Nashik")

    assert len(results) > 0
    top = results[0]
    assert "name" in top
    assert "latitude" in top
    assert "longitude" in top
    assert "Nashik" in top["name"]


def test_invalid_coordinates_handling():
    service = get_weather_service()
    with pytest.raises(ValueError):
        service.fetch_weather_parameters("invalid", "coordinates")
