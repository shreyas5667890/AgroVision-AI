"""Train, compare, tune, and persist crop recommendation models."""

from __future__ import annotations

import json
import sys
from datetime import datetime, timezone
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import ExtraTreesClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)
from sklearn.model_selection import RandomizedSearchCV, StratifiedKFold, cross_val_score, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import LabelEncoder
from xgboost import XGBClassifier

from ml.constants import (
    BEST_PARAMS_PATH,
    COMPARISON_PATH,
    CV_FOLDS,
    DATASET_CSV,
    DOCS_DIR,
    FEATURE_COLUMNS,
    LABEL_ENCODER_PATH,
    METADATA_PATH,
    MODEL_PATH,
    MODELS_DIR,
    PREPROCESSOR_PATH,
    RANDOM_SEED,
    TARGET_COLUMN,
    TEST_SIZE,
)
from ml.data_loader import dataset_summary, load_raw_dataset, prepare_features
from ml.preprocessing import build_preprocessor, get_feature_names_after_preprocessing


def _evaluate_model(name: str, model, x_test, y_test, cv, x_train, y_train) -> dict:
    y_pred = model.predict(x_test)
    y_proba = model.predict_proba(x_test) if hasattr(model, "predict_proba") else None

    metrics = {
        "model": name,
        "accuracy": round(float(accuracy_score(y_test, y_pred)), 4),
        "precision_macro": round(float(precision_score(y_test, y_pred, average="macro", zero_division=0)), 4),
        "recall_macro": round(float(recall_score(y_test, y_pred, average="macro", zero_division=0)), 4),
        "f1_macro": round(float(f1_score(y_test, y_pred, average="macro", zero_division=0)), 4),
        "f1_weighted": round(float(f1_score(y_test, y_pred, average="weighted", zero_division=0)), 4),
        "precision_weighted": round(
            float(precision_score(y_test, y_pred, average="weighted", zero_division=0)), 4
        ),
        "recall_weighted": round(float(recall_score(y_test, y_pred, average="weighted", zero_division=0)), 4),
        "confusion_matrix": confusion_matrix(y_test, y_pred).tolist(),
        "classification_report": classification_report(y_test, y_pred, zero_division=0),
    }

    cv_scores = cross_val_score(
        model,
        x_train,
        y_train,
        cv=cv,
        scoring="f1_macro",
        n_jobs=1,
    )
    metrics["cv_f1_macro_mean"] = round(float(cv_scores.mean()), 4)
    metrics["cv_f1_macro_std"] = round(float(cv_scores.std()), 4)

    if y_proba is not None and len(np.unique(y_test)) > 2:
        try:
            from sklearn.metrics import roc_auc_score

            metrics["roc_auc_ovr_weighted"] = round(
                float(
                    roc_auc_score(
                        y_test,
                        y_proba,
                        multi_class="ovr",
                        average="weighted",
                    )
                ),
                4,
            )
        except ValueError:
            metrics["roc_auc_ovr_weighted"] = None

    return metrics


def _candidate_models() -> dict:
    return {
        "Random Forest": RandomForestClassifier(
            n_estimators=200,
            random_state=RANDOM_SEED,
            class_weight="balanced_subsample",
            n_jobs=1,
        ),
        "XGBoost": XGBClassifier(
            objective="multi:softprob",
            eval_metric="mlogloss",
            random_state=RANDOM_SEED,
            n_estimators=200,
            tree_method="hist",
            n_jobs=1,
        ),
        "Extra Trees": ExtraTreesClassifier(
            n_estimators=200,
            random_state=RANDOM_SEED,
            class_weight="balanced",
            n_jobs=1,
        ),
        "Logistic Regression": LogisticRegression(
            max_iter=2000,
            random_state=RANDOM_SEED,
            class_weight="balanced",
            n_jobs=1,
        ),
    }


def _tuning_spaces() -> dict:
    return {
        "Random Forest": {
            "classifier__n_estimators": [200, 300, 400, 500],
            "classifier__max_depth": [None, 12, 20, 30],
            "classifier__min_samples_split": [2, 4, 8],
            "classifier__min_samples_leaf": [1, 2, 4],
        },
        "XGBoost": {
            "classifier__n_estimators": [200, 300, 400],
            "classifier__max_depth": [4, 6, 8, 10],
            "classifier__learning_rate": [0.03, 0.05, 0.1],
            "classifier__subsample": [0.7, 0.85, 1.0],
            "classifier__colsample_bytree": [0.7, 0.85, 1.0],
        },
        "Extra Trees": {
            "classifier__n_estimators": [300, 400, 600],
            "classifier__max_depth": [None, 15, 25],
            "classifier__min_samples_split": [2, 4, 8],
            "classifier__min_samples_leaf": [1, 2, 4],
        },
    }


def write_comparison_table(results: list[dict], path: Path) -> None:
    headers = [
        "Model",
        "Accuracy",
        "Precision (macro)",
        "Recall (macro)",
        "Macro F1",
        "Weighted F1",
        "CV Macro F1",
    ]
    lines = [
        "# Model Comparison",
        "",
        "| " + " | ".join(headers) + " |",
        "| " + " | ".join(["---"] * len(headers)) + " |",
    ]
    for item in results:
        lines.append(
            "| {model} | {accuracy} | {precision_macro} | {recall_macro} | {f1_macro} | {f1_weighted} | {cv_f1_macro_mean} ± {cv_f1_macro_std} |".format(
                **item
            )
        )
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def train_and_save() -> dict:
    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    DOCS_DIR.mkdir(parents=True, exist_ok=True)

    df = load_raw_dataset()
    df.to_csv(DATASET_CSV, index=False)
    summary = dataset_summary(df)
    x, y = prepare_features(df)

    label_encoder = LabelEncoder()
    y_encoded = label_encoder.fit_transform(y)

    x_train, x_test, y_train, y_test = train_test_split(
        x,
        y_encoded,
        test_size=TEST_SIZE,
        random_state=RANDOM_SEED,
        stratify=y_encoded,
    )

    preprocessor = build_preprocessor()
    x_train_processed = preprocessor.fit_transform(x_train)
    x_test_processed = preprocessor.transform(x_test)

    cv = StratifiedKFold(n_splits=CV_FOLDS, shuffle=True, random_state=RANDOM_SEED)
    comparison: list[dict] = []
    fitted_models: dict[str, object] = {}

    for name, estimator in _candidate_models().items():
        pipeline = Pipeline(
            steps=[
                ("preprocessor", build_preprocessor()),
                ("classifier", estimator),
            ]
        )
        pipeline.fit(x_train, y_train)
        x_train_cv = pipeline.named_steps["preprocessor"].transform(x_train)
        x_test_cv = pipeline.named_steps["preprocessor"].transform(x_test)
        classifier = pipeline.named_steps["classifier"]
        metrics = _evaluate_model(name, classifier, x_test_cv, y_test, cv, x_train_cv, y_train)
        comparison.append(metrics)
        fitted_models[name] = pipeline

    comparison.sort(key=lambda item: (item["f1_macro"], item["cv_f1_macro_mean"], item["accuracy"]), reverse=True)
    write_comparison_table(comparison, COMPARISON_PATH)

    best_name = comparison[0]["model"]
    best_pipeline = fitted_models[best_name]

    tuning_result = None
    if best_name in _tuning_spaces():
        search = RandomizedSearchCV(
            estimator=best_pipeline,
            param_distributions=_tuning_spaces()[best_name],
            n_iter=8,
            scoring="f1_macro",
            cv=cv,
            random_state=RANDOM_SEED,
            n_jobs=1,
            verbose=0,
        )
        search.fit(x_train, y_train)
        best_pipeline = search.best_estimator_
        tuning_result = {
            "model": best_name,
            "best_params": search.best_params_,
            "best_cv_f1_macro": round(float(search.best_score_), 4),
        }
        BEST_PARAMS_PATH.write_text(json.dumps(tuning_result, indent=2), encoding="utf-8")

    fitted_preprocessor = best_pipeline.named_steps["preprocessor"]
    fitted_classifier = best_pipeline.named_steps["classifier"]
    x_train_best = fitted_preprocessor.transform(x_train)
    x_test_best = fitted_preprocessor.transform(x_test)
    final_metrics = _evaluate_model(
        best_name,
        fitted_classifier,
        x_test_best,
        y_test,
        cv,
        x_train_best,
        y_train,
    )

    joblib.dump(fitted_preprocessor, PREPROCESSOR_PATH)
    joblib.dump(fitted_classifier, MODEL_PATH)
    joblib.dump(label_encoder, LABEL_ENCODER_PATH)

    explainability_method = (
        "feature_importances_"
        if hasattr(fitted_classifier, "feature_importances_")
        else "absolute_coefficients"
    )

    metadata = {
        "model_name": best_name,
        "version": "1.0",
        "training_date": datetime.now(timezone.utc).isoformat(),
        "dataset_version": "crop_augmented_research.xlsx",
        "dataset_rows": summary["rows"],
        "dataset_path": str(DATASET_CSV),
        "feature_names": get_feature_names_after_preprocessing(fitted_preprocessor),
        "target_column": TARGET_COLUMN,
        "target_classes": summary["target_classes"],
        "metrics": final_metrics,
        "comparison": comparison,
        "train_test_split": {
            "test_size": TEST_SIZE,
            "train_rows": int(len(x_train)),
            "test_rows": int(len(x_test)),
        },
        "random_seed": RANDOM_SEED,
        "cross_validation": {
            "folds": CV_FOLDS,
            "scoring": "f1_macro",
        },
        "explainability_method": explainability_method,
        "selected_by": "macro_f1, then cv macro f1, then accuracy",
        "tuning": tuning_result,
        "dropped_features": summary["dropped_features"],
        "synthetic_features_note": (
            "Several input columns are synthetic/derived research features. "
            "See docs/data_dictionary.md."
        ),
    }
    METADATA_PATH.write_text(json.dumps(metadata, indent=2), encoding="utf-8")

    return metadata


if __name__ == "__main__":
    result = train_and_save()
    print(json.dumps(result["metrics"], indent=2))
    print(f"\nSelected model: {result['model_name']}")
