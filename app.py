"""Flask application — unified AgroVision AI frontend + backend."""

from __future__ import annotations

import uuid
from pathlib import Path

from flask import Flask, jsonify, render_template, request
from flask_cors import CORS
from werkzeug.utils import secure_filename

from llm.rag_service import get_rag_service
from ml.constants import PROJECT_ROOT
from ml.disease_service import ALLOWED_EXTENSIONS, get_disease_service
from ml.predict import get_crop_service
from ml.validation import load_feature_ranges, validate_input
from retrieval.query_builder import build_agricultural_query

app = Flask(__name__)
CORS(app)

UPLOAD_DIR = PROJECT_ROOT / "uploads"
UPLOAD_DIR.mkdir(exist_ok=True)


def _allowed_file(filename: str) -> bool:
    return Path(filename).suffix.lower() in ALLOWED_EXTENSIONS


@app.route("/")
def index():
    return render_template("index.html")


@app.route("/crop-recommendation")
def crop_recommendation_page():
    feature_ranges = load_feature_ranges()
    soil_fields = {
        key: value for key, value in feature_ranges.items() if value.get("group") == "soil"
    }
    weather_fields = {
        key: value for key, value in feature_ranges.items() if value.get("group") == "weather"
    }
    return render_template(
        "crop_recommendation.html",
        soil_fields=soil_fields,
        weather_fields=weather_fields,
    )


@app.route("/disease-detection")
def disease_detection_page():
    return render_template("disease_detection.html")


@app.route("/query-builder")
def query_builder_page():
    return render_template("query_builder.html")


@app.get("/api/health")
def health():
    crop = get_crop_service()
    disease = get_disease_service()
    rag = get_rag_service()
    return jsonify(
        {
            "status": "ok",
            "services": {
                "crop_recommendation": {
                    "available": crop.is_available,
                    "label": "Crop Recommendation (Random Forest)",
                },
                "disease_detection": {
                    "available": disease.is_available,
                    "label": "Plant Disease Detection (YOLOv8)",
                },
                "rag": {
                    "available": rag.available,
                    "label": "Knowledge RAG (ChromaDB)",
                },
            },
            "model_available": crop.is_available,
            "disease_model_available": disease.is_available,
            "rag_available": rag.available,
        }
    )


@app.get("/api/crop-recommendation/features")
def feature_schema():
    return jsonify(load_feature_ranges())


@app.post("/api/crop-recommendation/predict")
def predict_crop():
    payload = request.get_json(silent=True) or {}
    cleaned, errors = validate_input(payload)
    if errors:
        return jsonify({"success": False, "errors": errors}), 400

    service = get_crop_service()
    if not service.is_available:
        return (
            jsonify(
                {
                    "success": False,
                    "errors": [
                        "Model unavailable. Train the model with: python ml/train.py"
                    ],
                }
            ),
            503,
        )

    try:
        prediction = service.predict(cleaned)
        return jsonify(
            {
                "success": True,
                "prediction": {
                    "recommended_crop": prediction["recommended_crop"],
                    "confidence": prediction["confidence"],
                    "suitability_score": prediction["suitability_score"],
                    "top_recommendations": prediction["top_recommendations"],
                    "alternatives": prediction["alternatives"],
                },
                "input_features": prediction["input_features"],
                "explanation": prediction["explanation"],
                "model": prediction["model"],
                "query_builder_payload": prediction["query_builder_payload"],
                "scoring_note": prediction["scoring_note"],
            }
        )
    except Exception as exc:
        return jsonify({"success": False, "errors": [str(exc)]}), 500


@app.post("/api/disease-detection/predict")
def predict_disease():
    if "image" not in request.files:
        return jsonify({"success": False, "errors": ["No image file provided"]}), 400

    file = request.files["image"]
    if not file or not file.filename:
        return jsonify({"success": False, "errors": ["Empty file upload"]}), 400

    if not _allowed_file(file.filename):
        return jsonify(
            {
                "success": False,
                "errors": [f"Unsupported format. Allowed: {', '.join(sorted(ALLOWED_EXTENSIONS))}"],
            }
        ), 400

    service = get_disease_service()
    if not service.is_available:
        return (
            jsonify(
                {
                    "success": False,
                    "errors": ["YOLO model not found. Place best.pt in models/ folder."],
                }
            ),
            503,
        )

    ext = Path(secure_filename(file.filename)).suffix.lower()
    save_name = f"{uuid.uuid4().hex}{ext}"
    save_path = UPLOAD_DIR / save_name
    file.save(save_path)

    try:
        result = service.predict(save_path)
        return jsonify({"success": True, "prediction": result})
    except Exception as exc:
        return jsonify({"success": False, "errors": [str(exc)]}), 500
    finally:
        if save_path.exists():
            save_path.unlink(missing_ok=True)


@app.post("/api/query-builder/generate")
def generate_query():
    payload = request.get_json(silent=True) or {}
    ml_payload = payload.get("ml_output") or payload
    if not ml_payload.get("crop"):
        return jsonify({"success": False, "errors": ["Missing ML output crop field"]}), 400

    query_bundle = build_agricultural_query(ml_payload)
    return jsonify({"success": True, "query_bundle": query_bundle})


@app.post("/api/rag/retrieve")
def rag_retrieve():
    payload = request.get_json(silent=True) or {}
    query = payload.get("query")
    crop = payload.get("crop")
    if not query:
        return jsonify({"success": False, "errors": ["Missing query"]}), 400

    rag = get_rag_service()
    result = rag.retrieve(query=query, crop=crop)
    status = 200 if result.get("success") else 503
    return jsonify(result), status


if __name__ == "__main__":
    app.run(debug=True, host="0.0.0.0", port=5000)
