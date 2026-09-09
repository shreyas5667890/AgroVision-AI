"""Open-Meteo weather service for dynamic environmental parameter fetching."""

from __future__ import annotations

import logging
from typing import Any

import requests
import requests_cache
from retry_requests import retry

logger = logging.getLogger(__name__)


class WeatherService:
    """Fetches environmental variables from Open-Meteo API based on farmer coordinates."""

    FORECAST_URL = "https://api.open-meteo.com/v1/forecast"
    GEOCODING_URL = "https://geocoding-api.open-meteo.com/v1/search"

    def __init__(self, cache_expire_after: int = 3600) -> None:
        # Cache API responses for 1 hour to optimize performance and prevent rate-limiting
        try:
            self.session = requests_cache.CachedSession(".cache", expire_after=cache_expire_after)
            self.session = retry(self.session, retries=3, backoff_factor=0.3)
        except Exception:
            self.session = requests.Session()

    def search_location(self, query: str, count: int = 5) -> list[dict[str, Any]]:
        """Search cities, villages, or districts via Open-Meteo Geocoding API."""
        if not query or len(query.strip()) < 2:
            return []

        params = {
            "name": query.strip(),
            "count": count,
            "language": "en",
            "format": "json",
        }

        try:
            resp = self.session.get(self.GEOCODING_URL, params=params, timeout=5)
            if resp.status_code == 200:
                data = resp.json()
                results = data.get("results", [])
                formatted = []
                for item in results:
                    admin = item.get("admin1") or item.get("admin2") or ""
                    country = item.get("country") or ""
                    sub_label = f"{admin}, {country}".strip(", ") if admin or country else ""
                    formatted.append({
                        "name": item.get("name"),
                        "latitude": item.get("latitude"),
                        "longitude": item.get("longitude"),
                        "country": country,
                        "admin1": admin,
                        "display_name": f"{item.get('name')} ({sub_label})" if sub_label else item.get("name"),
                        "elevation": item.get("elevation"),
                    })
                return formatted
        except Exception as exc:
            logger.warning("Geocoding search failed for '%s': %s", query, exc)

        return []

    def fetch_weather_parameters(self, latitude: float, longitude: float) -> dict[str, Any]:
        """
        Fetch the exact environmental/weather parameters matching the model's training features.

        Features extracted:
        - temperature: Mean air temperature (°C)
        - humidity: Relative humidity (%)
        - rainfall: Precipitation accumulation (mm)
        - temperature_min_c: Daily minimum temperature (°C)
        - temperature_max_c: Daily maximum temperature (°C)
        - wind_speed_m_s: Wind speed at 10m (m/s)
        - solar_radiation_MJ_m2_day: Daily shortwave solar radiation (MJ/m²/day)
        - vpd_kPa: Vapour pressure deficit (kPa)
        - reference_et0_mm_day: Reference evapotranspiration ET₀ (mm/day)
        - soil_moisture_pct: Volumetric soil moisture 0-1cm converted to %
        - soil_temperature_c: Soil temperature 0-6cm (°C)
        """
        try:
            lat = float(latitude)
            lon = float(longitude)
        except (ValueError, TypeError) as exc:
            raise ValueError(f"Invalid coordinates: latitude={latitude}, longitude={longitude}") from exc

        params = {
            "latitude": lat,
            "longitude": lon,
            "current": [
                "temperature_2m",
                "relative_humidity_2m",
                "precipitation",
                "wind_speed_10m",
                "soil_temperature_0cm",
                "soil_temperature_6cm",
                "soil_moisture_0_to_1cm",
                "surface_pressure",
            ],
            "daily": [
                "temperature_2m_max",
                "temperature_2m_min",
                "temperature_2m_mean",
                "precipitation_sum",
                "wind_speed_10m_max",
                "shortwave_radiation_sum",
                "et0_fao_evapotranspiration",
            ],
            "hourly": [
                "temperature_2m",
                "relative_humidity_2m",
                "vapour_pressure_deficit",
            ],
            "wind_speed_unit": "ms",
            "timezone": "auto",
            "past_days": 14,  # Used to estimate realistic recent rainfall
            "forecast_days": 1,
        }

        try:
            resp = self.session.get(self.FORECAST_URL, params=params, timeout=10)
            if resp.status_code != 200:
                raise RuntimeError(f"Open-Meteo returned status {resp.status_code}: {resp.text}")

            data = resp.json()
        except Exception as exc:
            logger.error("Open-Meteo API request failed: %s", exc)
            raise RuntimeError(f"Weather data could not be fetched from Open-Meteo: {exc}") from exc

        return self._parse_openmeteo_response(data, lat, lon)

    def _parse_openmeteo_response(
        self, data: dict[str, Any], lat: float, lon: float
    ) -> dict[str, Any]:
        """Map Open-Meteo JSON into validated canonical model features."""
        current = data.get("current", {})
        daily = data.get("daily", {})
        hourly = data.get("hourly", {})

        # 1. Temperature metrics (°C)
        daily_means = daily.get("temperature_2m_mean", [])
        daily_maxs = daily.get("temperature_2m_max", [])
        daily_mins = daily.get("temperature_2m_min", [])

        # The forecast day is the last element (index -1)
        temp_mean = daily_means[-1] if daily_means else current.get("temperature_2m", 25.0)
        temp_min = daily_mins[-1] if daily_mins else (temp_mean - 4.5)
        temp_max = daily_maxs[-1] if daily_maxs else (temp_mean + 5.5)

        # 2. Humidity (%)
        humidity = current.get("relative_humidity_2m")
        if humidity is None and hourly.get("relative_humidity_2m"):
            humidity = sum(hourly["relative_humidity_2m"][:24]) / len(hourly["relative_humidity_2m"][:24])
        humidity = float(humidity if humidity is not None else 65.0)

        # 3. Rainfall (mm)
        # Training dataset rainfall reflects seasonal/monthly cumulative rain (range 20 - 300 mm).
        # We calculate the sum of recent rainfall (past 14 days) + today's forecast, and scale to monthly baseline.
        precip_sums = daily.get("precipitation_sum", [])
        past_precip = sum(precip_sums) if precip_sums else (current.get("precipitation", 0.0) * 14)
        # Scale 14-day sum to a 30-day representative monthly precipitation
        rainfall_estimated = (past_precip / 14.0) * 30.0 if past_precip > 0 else 45.0
        # Clamp rainfall to training model's safe bounds [20.0, 300.0]
        rainfall = max(20.0, min(300.0, round(rainfall_estimated, 1)))

        # 4. Wind speed (m/s)
        wind_speed = current.get("wind_speed_10m")
        if wind_speed is None:
            daily_wind = daily.get("wind_speed_10m_max", [])
            wind_speed = daily_wind[-1] if daily_wind else 2.5
        wind_speed = max(0.3, min(6.0, round(float(wind_speed), 2)))

        # 5. Solar Radiation (MJ/m²/day)
        # Open-Meteo returns shortwave_radiation_sum in MJ/m²
        solar_rads = daily.get("shortwave_radiation_sum", [])
        solar_rad = solar_rads[-1] if solar_rads else 17.5
        solar_rad = max(9.0, min(28.0, round(float(solar_rad), 2)))

        # 6. Vapour Pressure Deficit (kPa)
        vpds = hourly.get("vapour_pressure_deficit", [])
        if vpds:
            vpd = sum(vpds[:24]) / len(vpds[:24])  # 24-hr mean VPD
        else:
            # Tetens approximation fallback for VPD from temp and humidity
            sat_vp = 0.61078 * (2.71828 ** ((17.27 * temp_mean) / (temp_mean + 237.3)))
            act_vp = sat_vp * (humidity / 100.0)
            vpd = max(0.01, sat_vp - act_vp)
        vpd = max(0.01, min(4.0, round(float(vpd), 2)))

        # 7. Reference Evapotranspiration ET₀ (mm/day)
        et0_list = daily.get("et0_fao_evapotranspiration", [])
        et0 = et0_list[-1] if et0_list else 4.8
        et0 = max(2.5, min(7.6, round(float(et0), 2)))

        # 8. Soil Moisture (% volumetric)
        # Open-Meteo returns volumetric fraction in m³/m³ (e.g. 0.28). Multiply by 100 -> 28%
        soil_m_frac = current.get("soil_moisture_0_to_1cm")
        if soil_m_frac is not None:
            soil_moisture = float(soil_m_frac) * 100.0
        else:
            soil_moisture = 22.5
        soil_moisture = max(5.0, min(40.0, round(soil_moisture, 1)))

        # 9. Soil Temperature (°C)
        soil_temp = current.get("soil_temperature_6cm") or current.get("soil_temperature_0cm")
        if soil_temp is None:
            soil_temp = temp_mean - 1.2
        soil_temp = max(7.0, min(44.0, round(float(soil_temp), 1)))

        weather_features = {
            "temperature": round(float(temp_mean), 2),
            "humidity": round(float(humidity), 1),
            "rainfall": round(float(rainfall), 1),
            "temperature_min_c": round(float(temp_min), 2),
            "temperature_max_c": round(float(temp_max), 2),
            "wind_speed_m_s": round(float(wind_speed), 2),
            "solar_radiation_MJ_m2_day": round(float(solar_rad), 2),
            "vpd_kPa": round(float(vpd), 2),
            "reference_et0_mm_day": round(float(et0), 2),
            "soil_moisture_pct": round(float(soil_moisture), 1),
            "soil_temperature_c": round(float(soil_temp), 1),
        }

        return {
            "success": True,
            "latitude": lat,
            "longitude": lon,
            "timezone": data.get("timezone", "UTC"),
            "elevation": data.get("elevation", 0),
            "weather_features": weather_features,
            "summary": (
                f"Conditions: {weather_features['temperature']}°C, "
                f"{weather_features['humidity']}% humidity, "
                f"{weather_features['rainfall']} mm estimated rainfall."
            ),
        }


_weather_service: WeatherService | None = None


def get_weather_service() -> WeatherService:
    """Singleton getter for WeatherService."""
    global _weather_service
    if _weather_service is None:
        _weather_service = WeatherService()
    return _weather_service
