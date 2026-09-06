"""Input validation for crop recommendation API."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from ml.constants import CONFIG_DIR, FEATURE_COLUMNS, PROJECT_ROOT


def load_feature_ranges() -> dict[str, dict[str, Any]]:
    path = CONFIG_DIR / "feature_ranges.json"
    with path.open("r", encoding="utf-8") as handle:
        return json.load(handle)


def validate_input(payload: dict[str, Any]) -> tuple[dict[str, float], list[str]]:
    """
    Validate incoming feature payload.

    Returns cleaned numeric features and a list of validation errors.
    """
    rules = load_feature_ranges()
    cleaned: dict[str, float] = {}
    errors: list[str] = []

    for feature in FEATURE_COLUMNS:
        if feature not in payload:
            errors.append(f"Missing required field: {feature}")
            continue

        raw_value = payload[feature]
        if raw_value is None or (isinstance(raw_value, str) and not raw_value.strip()):
            errors.append(f"Missing required field: {feature}")
            continue

        try:
            value = float(raw_value)
        except (TypeError, ValueError):
            errors.append(f"{feature} must be numeric")
            continue

        if value < 0 and feature in {"N", "P", "K", "rainfall", "humidity"}:
            errors.append(f"{feature} cannot be negative")

        rule = rules.get(feature, {})
        min_val = rule.get("min")
        max_val = rule.get("max")
        label = rule.get("label", feature)

        if min_val is not None and value < min_val:
            errors.append(f"{label} ({feature}) below minimum allowed value ({min_val})")
        if max_val is not None and value > max_val:
            errors.append(f"{label} ({feature}) above maximum allowed value ({max_val})")

        cleaned[feature] = value

    return cleaned, errors
