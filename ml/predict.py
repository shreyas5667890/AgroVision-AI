"""Model-based prediction and explainability."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd

from ml.constants import (
    FEATURE_COLUMNS,
    LABEL_ENCODER_PATH,
    METADATA_PATH,
    MODEL_PATH,
    PREPROCESSOR_PATH,
    TARGET_COLUMN,
)
from ml.preprocessing import get_feature_names_after_preprocessing


class CropRecommendationService:
    """Load trained artifacts and produce research-grade predictions."""

    def __init__(
        self,
        model_path: Path = MODEL_PATH,
        preprocessor_path: Path = PREPROCESSOR_PATH,
        metadata_path: Path = METADATA_PATH,
        label_encoder_path: Path = LABEL_ENCODER_PATH,
    ) -> None:
        self.model_path = model_path
        self.preprocessor_path = preprocessor_path
        self.metadata_path = metadata_path
        self.label_encoder_path = label_encoder_path
        self.model = None
        self.preprocessor = None
        self.label_encoder = None
        self.metadata: dict[str, Any] = {}
        self.feature_names: list[str] = FEATURE_COLUMNS.copy()
        self._loaded = False

    @property
    def is_available(self) -> bool:
        if getattr(self, "_load_failed", False):
            return False
        return (
            self.model_path.exists()
            and self.preprocessor_path.exists()
            and self.metadata_path.exists()
            and self.label_encoder_path.exists()
        )

    def load(self) -> None:
        if not (
            self.model_path.exists()
            and self.preprocessor_path.exists()
            and self.metadata_path.exists()
            and self.label_encoder_path.exists()
        ):
            raise FileNotFoundError(
                "Trained model artifacts not found. Run ml/train.py first."
            )
        try:
            self.preprocessor = joblib.load(self.preprocessor_path)
            self.model = joblib.load(self.model_path)
            self.label_encoder = joblib.load(self.label_encoder_path)
            with self.metadata_path.open("r", encoding="utf-8") as handle:
                self.metadata = json.load(handle)
            self.feature_names = self.metadata.get("feature_names", FEATURE_COLUMNS)
            self._loaded = True
            self._load_failed = False
        except Exception as exc:
            self._load_failed = True
            self._loaded = False
            raise RuntimeError(
                f"Failed to load crop model artifacts ({exc}). Retrain with: python ml/train.py"
            ) from exc

    def _ensure_loaded(self) -> None:
        if not self._loaded:
            self.load()

    def predict(self, features: dict[str, float]) -> dict[str, Any]:
        self._ensure_loaded()

        row = pd.DataFrame([{name: features[name] for name in FEATURE_COLUMNS}])
        transformed = self.preprocessor.transform(row)

        probabilities = self.model.predict_proba(transformed)[0]
        class_labels = self.label_encoder.inverse_transform(self.model.classes_)
        ranked = sorted(
            zip(class_labels, probabilities),
            key=lambda item: item[1],
            reverse=True,
        )

        recommended_crop, confidence = ranked[0]
        recommended_crop = str(recommended_crop).lower()
        top_three = [
            {"crop": str(crop).lower(), "confidence": round(float(prob), 4)}
            for crop, prob in ranked[:3]
        ]
        alternatives = top_three[1:]

        suitability_score = round(float(confidence) * 100, 2)

        explanation = self._build_explanation(
            transformed[0],
            recommended_crop,
            features,
        )

        query_builder_payload = self._build_query_builder_payload(
            recommended_crop=recommended_crop,
            confidence=float(confidence),
            alternatives=alternatives,
            features=features,
            explanation=explanation,
        )

        return {
            "recommended_crop": recommended_crop,
            "confidence": round(float(confidence), 4),
            "suitability_score": suitability_score,
            "top_recommendations": top_three,
            "alternatives": alternatives,
            "input_features": features,
            "explanation": explanation,
            "query_builder_payload": query_builder_payload,
            "model": {
                "name": self.metadata.get("model_name", "Unknown"),
                "version": self.metadata.get("version", "1.0"),
            },
            "scoring_note": (
                "Suitability score = predicted class probability × 100. "
                "Model confidence is the raw probability assigned to the recommended crop."
            ),
        }

    def _build_explanation(
        self,
        transformed_row: np.ndarray,
        recommended_crop: str,
        raw_features: dict[str, float],
    ) -> dict[str, Any]:
        importances = self._get_feature_importances()
        if not importances:
            return {
                "method": "unavailable",
                "important_factors": [],
                "note": "Feature importance unavailable for this model type.",
            }

        ranked = sorted(importances.items(), key=lambda x: x[1], reverse=True)
        max_importance = ranked[0][1] if ranked else 1.0

        factors = []
        for feature, importance in ranked[:6]:
            if importance <= 0:
                continue
            ratio = importance / max_importance if max_importance else 0
            if ratio >= 0.66:
                level = "High influence"
            elif ratio >= 0.33:
                level = "Moderate influence"
            else:
                level = "Low influence"

            factors.append(
                {
                    "feature": feature,
                    "label": self._feature_label(feature),
                    "influence": level,
                    "importance_score": round(float(importance), 4),
                    "input_value": raw_features.get(feature),
                }
            )

        return {
            "method": self.metadata.get("explainability_method", "feature_importance"),
            "recommended_crop": recommended_crop,
            "important_factors": factors,
        }

    def _get_feature_importances(self) -> dict[str, float]:
        self._ensure_loaded()
        if hasattr(self.model, "feature_importances_"):
            names = get_feature_names_after_preprocessing(self.preprocessor)
            values = self.model.feature_importances_
            return {name: float(value) for name, value in zip(names, values)}

        if hasattr(self.model, "coef_"):
            names = get_feature_names_after_preprocessing(self.preprocessor)
            coef = np.mean(np.abs(self.model.coef_), axis=0)
            return {name: float(value) for name, value in zip(names, coef)}

        return {}

    @staticmethod
    def _feature_label(feature: str) -> str:
        labels = {
            "N": "Nitrogen",
            "P": "Phosphorus",
            "K": "Potassium",
            "ph": "Soil pH",
            "temperature": "Temperature",
            "humidity": "Humidity",
            "rainfall": "Rainfall",
            "soil_moisture_pct": "Soil Moisture",
            "organic_carbon_g_kg": "Organic Carbon",
            "electrical_conductivity_dS_m": "Electrical Conductivity",
            "soil_temperature_c": "Soil Temperature",
            "temperature_min_c": "Minimum Temperature",
            "temperature_max_c": "Maximum Temperature",
            "wind_speed_m_s": "Wind Speed",
            "solar_radiation_MJ_m2_day": "Solar Radiation",
            "vpd_kPa": "Vapour Pressure Deficit",
            "reference_et0_mm_day": "Reference ET₀",
            "total_npk": "Total NPK",
            "npk_balance_index": "NPK Balance Index",
            "soil_fertility_index": "Soil Fertility Index",
        }
        return labels.get(feature, feature.replace("_", " ").title())

    @staticmethod
    def _build_query_builder_payload(
        recommended_crop: str,
        confidence: float,
        alternatives: list[dict[str, Any]],
        features: dict[str, float],
        explanation: dict[str, Any],
    ) -> dict[str, Any]:
        soil_keys = {
            "N": "nitrogen",
            "P": "phosphorus",
            "K": "potassium",
            "ph": "ph",
            "soil_moisture_pct": "soil_moisture_pct",
            "organic_carbon_g_kg": "organic_carbon_g_kg",
            "electrical_conductivity_dS_m": "electrical_conductivity",
            "soil_temperature_c": "soil_temperature_c",
            "total_npk": "total_npk",
            "npk_balance_index": "npk_balance_index",
            "soil_fertility_index": "soil_fertility_index",
        }
        weather_keys = {
            "temperature": "temperature",
            "humidity": "humidity",
            "rainfall": "rainfall",
            "temperature_min_c": "temperature_min_c",
            "temperature_max_c": "temperature_max_c",
            "wind_speed_m_s": "wind_speed_m_s",
            "solar_radiation_MJ_m2_day": "solar_radiation",
            "vpd_kPa": "vpd_kPa",
            "reference_et0_mm_day": "reference_et0_mm_day",
        }

        return {
            "crop": recommended_crop,
            "confidence": confidence,
            "top_alternatives": [item["crop"] for item in alternatives],
            "soil": {alias: features[key] for key, alias in soil_keys.items() if key in features},
            "weather": {
                alias: features[key] for key, alias in weather_keys.items() if key in features
            },
            "important_features": [
                factor["feature"] for factor in explanation.get("important_factors", [])[:5]
            ],
            "target_column": TARGET_COLUMN,
        }


_service: CropRecommendationService | None = None


def get_crop_service() -> CropRecommendationService:
    global _service
    if _service is None:
        _service = CropRecommendationService()
        if _service.is_available:
            try:
                _service.load()
            except Exception:
                pass
    return _service
