"""Reproducible preprocessing pipeline for crop recommendation."""

from __future__ import annotations

from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from ml.constants import FEATURE_COLUMNS


def build_preprocessor() -> ColumnTransformer:
    """
    Build a leakage-safe preprocessing pipeline.

    Numeric imputation and scaling are fit only on training data
    when used inside a proper train/test workflow.
    """
    numeric_pipeline = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
        ]
    )

    return ColumnTransformer(
        transformers=[
            ("numeric", numeric_pipeline, FEATURE_COLUMNS),
        ],
        remainder="drop",
        verbose_feature_names_out=False,
    )


def get_feature_names_after_preprocessing(preprocessor: ColumnTransformer) -> list[str]:
    """Return feature names preserved by the preprocessor."""
    try:
        return list(preprocessor.get_feature_names_out())
    except AttributeError:
        return FEATURE_COLUMNS.copy()
