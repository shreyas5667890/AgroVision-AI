"""Dataset loading and export utilities."""

from __future__ import annotations

import json
from pathlib import Path

import pandas as pd

from ml.constants import (
    DATASET_CSV,
    DATASET_XLSX,
    DROPPED_FEATURES,
    FEATURE_COLUMNS,
    TARGET_COLUMN,
)


def load_raw_dataset(source: Path | None = None) -> pd.DataFrame:
    """Load the crop dataset from CSV or XLSX."""
    csv_path = source or DATASET_CSV
    xlsx_path = DATASET_XLSX

    if csv_path.exists():
        return pd.read_csv(csv_path)

    if xlsx_path.exists():
        df = pd.read_excel(xlsx_path)
        csv_path.parent.mkdir(parents=True, exist_ok=True)
        df.to_csv(csv_path, index=False)
        return df

    raise FileNotFoundError(
        f"No dataset found. Expected {csv_path} or {xlsx_path}."
    )


def prepare_features(df: pd.DataFrame) -> tuple[pd.DataFrame, pd.Series]:
    """Return feature matrix and target, dropping redundant columns."""
    working = df.copy()
    for col in DROPPED_FEATURES:
        if col in working.columns:
            working = working.drop(columns=[col])

    missing = [c for c in FEATURE_COLUMNS if c not in working.columns]
    if missing:
        raise ValueError(f"Dataset missing required columns: {missing}")

    x = working[FEATURE_COLUMNS].copy()
    y = working[TARGET_COLUMN].astype(str).str.strip().str.lower()
    return x, y


def dataset_summary(df: pd.DataFrame) -> dict:
    """Compute dataset statistics for documentation."""
    numeric = df.select_dtypes(include="number")
    summary = {
        "rows": int(len(df)),
        "columns": int(len(df.columns)),
        "column_names": list(df.columns),
        "dtypes": {col: str(dtype) for col, dtype in df.dtypes.items()},
        "missing_values": df.isnull().sum().to_dict(),
        "duplicate_rows": int(df.duplicated().sum()),
        "target_column": TARGET_COLUMN,
        "target_classes": sorted(df[TARGET_COLUMN].astype(str).str.lower().unique()),
        "target_class_count": int(df[TARGET_COLUMN].nunique()),
        "feature_columns": FEATURE_COLUMNS,
        "dropped_features": DROPPED_FEATURES,
        "numeric_summary": json.loads(numeric.describe().to_json()),
        "correlation": json.loads(numeric.corr().round(4).to_json()),
    }
    return summary
