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
    ml_payload = payload.get("ml_output") or payload.get("context") or payload
    has_valid_field = any(
        ml_payload.get(k)
        for k in [
            "crop",
            "current_crop",
            "recommended_crop",
            "disease_predictions",
            "detected_disease",
            "predicted_disease",
            "user_question",
        ]
    )
    if not has_valid_field:
        return (
            jsonify(
                {
                    "success": False,
                    "errors": [
                        "Missing context fields. Provide at least one of: current_crop, "
                        "recommended_crop, disease_predictions, detected_disease, or user_question."
                    ],
                }
            ),
            400,
        )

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


@app.post("/api/graph-rag/retrieve")
def graph_rag_retrieve():
    """Execute Graph RAG retrieval for a structured query or natural question."""
    payload = request.get_json(silent=True) or {}
    query = payload.get("query")
    top_k = payload.get("top_k", 10)
    if not query:
        return jsonify({"success": False, "errors": ["Missing query"]}), 400

    from retrieval.graph_rag_service import graph_retrieve

    result = graph_retrieve(query=query, top_k=top_k)
    status = 200 if result.get("available") else 503
    return jsonify(dict(result)), status


@app.post("/api/retrieval/fused")
def retrieval_fused_endpoint():
    """Execute unified Retrieval Fusion across ChromaDB, BM25, and Neo4j Graph RAG."""
    payload = request.get_json(silent=True) or {}
    query = payload.get("query")
    top_k = payload.get("top_k", 10)
    vector_weight = payload.get("vector_weight")
    bm25_weight = payload.get("bm25_weight")
    graph_weight = payload.get("graph_weight")
    if not query:
        return jsonify({"success": False, "errors": ["Missing query"]}), 400

    from retrieval.fusion_service import fused_retrieve

    result = fused_retrieve(
        query=query,
        top_k=top_k,
        vector_weight=vector_weight,
        bm25_weight=bm25_weight,
        graph_weight=graph_weight,
    )
    status = 200 if result.get("available") else 503
    return jsonify(dict(result)), status


@app.post("/api/retrieval/reranked")
def retrieval_reranked_endpoint():
    """Execute complete retrieval pipeline with Cross-Encoder reranking."""
    payload = request.get_json(silent=True) or {}
    query = payload.get("query")
    candidate_k = payload.get("candidate_k", 20)
    final_k = payload.get("final_k", 5)
    crop = payload.get("crop")
    disease = payload.get("disease")
    vector_weight = payload.get("vector_weight")
    bm25_weight = payload.get("bm25_weight")
    graph_weight = payload.get("graph_weight")

    if not query:
        return jsonify({"available": False, "results": [], "errors": {"query": "Missing query"}}), 400

    from retrieval.reranker_service import rerank_retrieval

    result = rerank_retrieval(
        query=query,
        candidate_k=candidate_k,
        final_k=final_k,
        crop=crop,
        disease=disease,
        vector_weight=vector_weight,
        bm25_weight=bm25_weight,
        graph_weight=graph_weight,
    )
    status = 200 if result.get("available") else 503
    return jsonify(dict(result)), status


@app.post("/api/retrieval/crag")
def retrieval_crag_endpoint():
    """Execute Corrective RAG (CRAG) retrieval with relevance evaluation and query correction."""
    payload = request.get_json(silent=True) or {}
    query = payload.get("query")
    candidate_k = payload.get("candidate_k", 20)
    final_k = payload.get("final_k", 5)
    crop = payload.get("crop")
    disease = payload.get("disease")
    threshold = payload.get("threshold")
    max_attempts = payload.get("max_attempts")
    vector_weight = payload.get("vector_weight")
    bm25_weight = payload.get("bm25_weight")
    graph_weight = payload.get("graph_weight")

    # Support structured dictionary query or query with ml_context
    ml_context = payload.get("ml_context")
    if isinstance(query, dict) and ml_context and isinstance(ml_context, dict):
        query = {**ml_context, **query}
    elif isinstance(query, str) and ml_context and isinstance(ml_context, dict):
        merged = dict(ml_context)
        merged["user_question"] = query
        query = merged

    if not query:
        return jsonify({"available": False, "results": [], "errors": {"query": "Missing query"}}), 400

    from retrieval.crag_service import execute_crag

    result = execute_crag(
        query=query,
        candidate_k=candidate_k,
        final_k=final_k,
        crop=crop,
        disease=disease,
        threshold=threshold,
        max_attempts=max_attempts,
        vector_weight=vector_weight,
        bm25_weight=bm25_weight,
        graph_weight=graph_weight,
    )
    status = 200 if result.get("available") else 503
    return jsonify(dict(result)), status


@app.post("/api/retrieval/validated")
def retrieval_validated_endpoint():
    """Execute complete retrieval pipeline with Evidence Validation producing VerifiedContext."""
    payload = request.get_json(silent=True) or {}
    query = payload.get("query")
    candidate_k = payload.get("candidate_k", 20)
    final_k = payload.get("final_k", 5)
    crop = payload.get("crop")
    disease = payload.get("disease")
    threshold = payload.get("threshold")
    max_attempts = payload.get("max_attempts")
    min_relevance = payload.get("min_relevance")
    vector_weight = payload.get("vector_weight")
    bm25_weight = payload.get("bm25_weight")
    graph_weight = payload.get("graph_weight")

    # Support structured dictionary query or query with ml_context
    ml_context = payload.get("ml_context")
    if isinstance(query, dict) and ml_context and isinstance(ml_context, dict):
        query = {**ml_context, **query}
    elif isinstance(query, str) and ml_context and isinstance(ml_context, dict):
        merged = dict(ml_context)
        merged["user_question"] = query
        query = merged

    if not query:
        return jsonify({"available": False, "verified_evidence": [], "errors": {"query": "Missing query"}}), 400

    from retrieval.evidence_service import validate_retrieval

    result = validate_retrieval(
        query=query,
        candidate_k=candidate_k,
        final_k=final_k,
        crop=crop,
        disease=disease,
        threshold=threshold,
        max_attempts=max_attempts,
        min_relevance=min_relevance,
        vector_weight=vector_weight,
        bm25_weight=bm25_weight,
        graph_weight=graph_weight,
    )
    status = 200 if result.get("available") else 503
    return jsonify(dict(result)), status


@app.post("/api/generate")
def generate_advisory_endpoint():
    """
    Execute end-to-end evidence synthesis generating a structured agricultural advisory.
    Integrates ML predictions, hybrid retrieval, fusion, reranking, CRAG, evidence validation,
    and closed-world LLM synthesis.
    """
    payload = request.get_json(silent=True) or {}
    query = payload.get("query")
    ml_context = payload.get("ml_context") or payload.get("ml_predictions") or {}
    farm_context = payload.get("farm_context") or {}
    verified_context = payload.get("verified_context")

    candidate_k = payload.get("candidate_k", 20)
    final_k = payload.get("final_k", 5)
    crop = payload.get("crop")
    disease = payload.get("disease")
    threshold = payload.get("threshold")
    max_attempts = payload.get("max_attempts")
    min_relevance = payload.get("min_relevance")
    vector_weight = payload.get("vector_weight")
    bm25_weight = payload.get("bm25_weight")
    graph_weight = payload.get("graph_weight")

    if not query and not ml_context:
        return jsonify({
            "success": False,
            "errors": {"query": "Missing required query or ml_context"}
        }), 400

    from llm.advisory_service import get_advisory_service

    service = get_advisory_service()

    result = service.generate_advisory(
        query=query or ml_context,
        ml_predictions=ml_context,
        farm_context=farm_context,
        verified_context=verified_context,
        candidate_k=candidate_k,
        final_k=final_k,
        crop=crop,
        disease=disease,
        threshold=threshold,
        max_attempts=max_attempts,
        min_relevance=min_relevance,
        vector_weight=vector_weight,
        bm25_weight=bm25_weight,
        graph_weight=graph_weight,
    )
    status = 200 if result.get("validation_status") != "failed" else 500
    return jsonify(result), status


if __name__ == "__main__":
    app.run(debug=True, host="0.0.0.0", port=5000)





