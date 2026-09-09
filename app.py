"""Flask application — unified AgroVision AI frontend + backend."""

from __future__ import annotations

import json
import time
import uuid
from pathlib import Path
from typing import Any

from flask import Flask, jsonify, render_template, request
from flask_cors import CORS
from werkzeug.utils import secure_filename

import config
from llm.generator import generate_agricultural_advisory
from llm.models import MLPredictionContext
from llm.rag_service import get_rag_service
from ml.constants import FEATURE_COLUMNS, PROJECT_ROOT
from ml.disease_service import ALLOWED_EXTENSIONS, get_disease_service
from ml.feature_pipeline import build_model_features, calculate_derived_features
from ml.predict import get_crop_service
from ml.soil_pdf_service import get_soil_extractor
from ml.validation import load_feature_ranges, validate_input
from ml.weather_service import get_weather_service
from retrieval.evidence_service import validate_retrieval
from retrieval.query_builder import build_agricultural_query, parse_disease_label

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


@app.post("/api/soil-report/extract")
def extract_soil_report():
    """Extract and normalize soil parameters from uploaded Soil Test Report PDF."""
    file = (
        request.files.get("soil_report")
        or request.files.get("file")
        or request.files.get("pdf")
    )
    if not file or not file.filename:
        return jsonify({
            "success": False,
            "errors": ["Please upload a valid Soil Test Report PDF file."]
        }), 400

    if not file.filename.lower().endswith(".pdf"):
        return jsonify({
            "success": False,
            "errors": ["Only PDF documents (.pdf) are supported for soil report extraction."]
        }), 400

    try:
        pdf_bytes = file.read()
        if not pdf_bytes or len(pdf_bytes) < 100:
            return jsonify({
                "success": False,
                "errors": ["The uploaded PDF file appears to be empty or corrupted."]
            }), 400

        extractor = get_soil_extractor()
        result = extractor.extract_from_pdf(pdf_bytes)

        status_code = 200 if result.get("is_valid") else 200
        return jsonify(result), status_code
    except Exception as exc:
        return jsonify({
            "success": False,
            "is_valid": False,
            "message": "An error occurred while reading the soil report. Please ensure the document is clear.",
            "errors": [str(exc)]
        }), 500


@app.get("/api/location/search")
def search_location_endpoint():
    """Search cities, villages, and districts via Open-Meteo Geocoding API."""
    query = request.args.get("q", "").strip() or request.args.get("query", "").strip()
    if not query or len(query) < 2:
        return jsonify({"success": True, "locations": []})

    service = get_weather_service()
    locations = service.search_location(query)
    return jsonify({"success": True, "locations": locations})


@app.post("/api/weather/fetch")
def fetch_weather_endpoint():
    """Fetch 10 environmental and weather variables for given latitude & longitude."""
    payload = request.get_json(silent=True) or {}
    lat = payload.get("latitude") or request.form.get("latitude")
    lon = payload.get("longitude") or request.form.get("longitude")

    if lat is None or lon is None:
        return jsonify({
            "success": False,
            "errors": ["Latitude and longitude are required to fetch weather parameters."]
        }), 400

    try:
        lat_f = float(lat)
        lon_f = float(lon)
    except (ValueError, TypeError):
        return jsonify({
            "success": False,
            "errors": [f"Invalid coordinate format: latitude={lat}, longitude={lon}"]
        }), 400

    service = get_weather_service()
    try:
        weather_res = service.fetch_weather_parameters(lat_f, lon_f)
        return jsonify(weather_res), 200
    except Exception as exc:
        return jsonify({
            "success": False,
            "errors": [f"Unable to fetch weather data for your location: {exc}"]
        }), 500


@app.post("/api/crop-recommendation/recommend")
@app.post("/api/recommend")
def recommend_crop_automated():
    """
    Automated Crop Recommendation Pipeline (Phase 13).
    
    Accepts:
    1. Soil Test Report PDF (or pre-extracted soil dictionary)
    2. Farm Location (latitude, longitude)
    
    Automatically extracts soil values, fetches Open-Meteo weather,
    calculates derived features (total_npk, npk_balance_index, soil_fertility_index),
    applies fitted scaler, and executes crop recommendation model.
    """
    soil_data: dict[str, Any] = {}
    extraction_report: dict[str, Any] | None = None

    # Step 1: Soil Data Extraction
    # Check if a PDF file was uploaded
    uploaded_pdf = (
        request.files.get("soil_report")
        or request.files.get("file")
        or request.files.get("pdf")
    )
    if uploaded_pdf and uploaded_pdf.filename:
        if not uploaded_pdf.filename.lower().endswith(".pdf"):
            return jsonify({
                "success": False,
                "errors": ["The uploaded soil report must be a PDF file (.pdf)."]
            }), 400
        try:
            pdf_bytes = uploaded_pdf.read()
            extractor = get_soil_extractor()
            extraction_report = extractor.extract_from_pdf(pdf_bytes)
            if not extraction_report.get("is_valid"):
                missing = extraction_report.get("missing_critical_fields", [])
                missing_str = ", ".join(missing) if missing else "required nutrients"
                return jsonify({
                    "success": False,
                    "errors": [
                        f"Some essential soil parameters ({missing_str}) could not be read from your report. "
                        "Please upload a clearer soil-test report or provide values manually."
                    ],
                    "extraction_report": extraction_report,
                }), 400
            soil_data = extraction_report.get("extracted_soil_data", {})
        except Exception as exc:
            return jsonify({
                "success": False,
                "errors": [f"Failed to process soil report PDF: {exc}"]
            }), 400
    else:
        # Check if JSON payload or form fields were provided
        json_payload = request.get_json(silent=True) or {}
        if isinstance(json_payload.get("soil_data"), dict):
            soil_data.update(json_payload["soil_data"])
        elif isinstance(json_payload.get("soil"), dict):
            soil_data.update(json_payload["soil"])
        else:
            # Check direct JSON / form keys
            for key in ["N", "P", "K", "ph", "organic_carbon_g_kg", "electrical_conductivity_dS_m", "soil_moisture_pct", "soil_temperature_c"]:
                val = json_payload.get(key) if key in json_payload else request.form.get(key)
                if val is not None and val != "":
                    try:
                        soil_data[key] = float(val)
                    except ValueError:
                        pass

    # Step 2: Location & Weather Data
    json_payload = request.get_json(silent=True) or {}
    lat = (
        json_payload.get("latitude")
        or request.form.get("latitude")
        or (json_payload.get("location", {}) if isinstance(json_payload.get("location"), dict) else {}).get("latitude")
    )
    lon = (
        json_payload.get("longitude")
        or request.form.get("longitude")
        or (json_payload.get("location", {}) if isinstance(json_payload.get("location"), dict) else {}).get("longitude")
    )

    weather_data: dict[str, Any] = {}
    weather_summary: str = ""

    if lat is not None and lon is not None:
        try:
            weather_service = get_weather_service()
            weather_res = weather_service.fetch_weather_parameters(float(lat), float(lon))
            weather_data = weather_res.get("weather_features", {})
            weather_summary = weather_res.get("summary", "")
        except Exception as exc:
            return jsonify({
                "success": False,
                "errors": [f"Weather data could not be fetched for your farm location: {exc}"]
            }), 500
    elif isinstance(json_payload.get("weather_data"), dict):
        weather_data = json_payload["weather_data"]
    elif isinstance(json_payload.get("weather"), dict):
        weather_data = json_payload["weather"]
    else:
        return jsonify({
            "success": False,
            "errors": ["Farm location (latitude & longitude) or weather data is required."]
        }), 400

    # Step 3: Feature Construction & Exact Derived Feature Calculation
    try:
        ordered_features, validation_errors = build_model_features(soil_data, weather_data)
    except Exception as exc:
        return jsonify({
            "success": False,
            "errors": [f"Feature construction error: {exc}"]
        }), 400

    if validation_errors:
        return jsonify({
            "success": False,
            "errors": validation_errors,
            "model_features": ordered_features,
        }), 400

    # Step 4: Run ML Prediction
    crop_service = get_crop_service()
    if not crop_service.is_available:
        return jsonify({
            "success": False,
            "errors": ["Crop recommendation model unavailable. Train model with: python ml/train.py"]
        }), 503

    try:
        prediction = crop_service.predict(ordered_features)
        return jsonify({
            "success": True,
            "prediction": {
                "recommended_crop": prediction["recommended_crop"],
                "confidence": prediction["confidence"],
                "suitability_score": prediction["suitability_score"],
                "top_recommendations": prediction["top_recommendations"],
                "alternatives": prediction["alternatives"],
            },
            "soil_data": soil_data,
            "weather_data": weather_data,
            "weather_summary": weather_summary,
            "model_features": ordered_features,
            "explanation": prediction["explanation"],
            "model": prediction["model"],
            "query_builder_payload": prediction["query_builder_payload"],
            "scoring_note": prediction["scoring_note"],
            "extraction_report": extraction_report,
        }), 200
    except Exception as exc:
        return jsonify({
            "success": False,
            "errors": [f"Model prediction error: {exc}"]
        }), 500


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
    ml_context = (
        payload.get("ml_prediction")
        or payload.get("ml_context")
        or payload.get("ml_predictions")
        or {}
    )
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
            "errors": {"query": "Missing required query or ml_prediction context"}
        }), 400

    try:
        if verified_context is not None:
            # Consume pre-validated evidence directly without performing retrieval
            from llm.generator import generate_agricultural_advisory
            adv_response = generate_agricultural_advisory(
                user_query=query,
                ml_prediction=ml_context,
                verified_context=verified_context,
            )
            result = dict(adv_response)
        else:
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

        structured_response = {
            "crop": result.get("crop", "Unknown"),
            "predicted_disease": result.get("predicted_disease"),
            "confidence": result.get("confidence"),
            "alternative_predictions": result.get("alternative_predictions") or [],
            "explanation": result.get("explanation") or "",
            "symptoms": result.get("symptoms") or [],
            "cause": result.get("cause"),
            "why_it_may_occur": result.get("why_it_may_occur") or "",
            "treatment": result.get("treatment") or [],
            "prevention": result.get("prevention") or [],
            "crop_management": result.get("crop_management") or [],
            "uncertainty": result.get("uncertainty", ""),
            "evidence": result.get("evidence") or [],
        }

        # Format response matching Phase 11 Section 19 schema with full backward compatibility
        out = dict(result)
        out["success"] = result.get("validation_status") != "failed"
        out["response"] = structured_response

        status = 200 if out["success"] else 500
        return jsonify(out), status

    except Exception as exc:
        clean_msg = str(exc)
        # Redact any accidental secret in error message
        for secret in [
            getattr(config, "LLM_API_KEY", ""),
            getattr(config, "GOOGLE_API_KEY", ""),
            getattr(config, "OPENROUTER_API_KEY", ""),
        ]:
            if secret and secret in clean_msg:
                clean_msg = clean_msg.replace(secret, "[REDACTED]")
        return jsonify({
            "success": False,
            "errors": {"generation": clean_msg},
        }), 500


@app.post("/api/analyze")
def analyze_endpoint():
    """
    Unified End-to-End Analysis Orchestrator Endpoint (Phase 12).
    
    Coordinates the complete diagnostic pipeline:
    1. Input Validation (Leaf image, farm soil/weather features, optional crop & query)
    2. Crop Recommendation ML (Random Forest)
    3. Disease Detection ML (YOLOv8)
    4. Context-Aware Query Building (Preserving current_crop vs recommended_crop)
    5. Hybrid Retrieval (ChromaDB + BM25 + Neo4j Graph RAG)
    6. Retrieval Fusion + Cross-Encoder Reranking + Corrective RAG (CRAG)
    7. Evidence Validation -> VerifiedContext
    8. Grounded LLM Advisory Synthesis (Closed-world Gemini generation)
    9. Graceful Degradation Handling (Neo4j / Gemini offline)
    """
    t_pipeline_start = time.perf_counter()
    latency_breakdown: dict[str, float] = {}

    # ── 1. Image Validation ───────────────────────────────────────────────
    if "image" not in request.files:
        return jsonify({"success": False, "errors": ["No image file provided"]}), 400

    file = request.files["image"]
    if not file or not file.filename:
        return jsonify({"success": False, "errors": ["Empty file upload"]}), 400

    if not _allowed_file(file.filename):
        return jsonify({
            "success": False,
            "errors": [f"Unsupported format. Allowed: {', '.join(sorted(ALLOWED_EXTENSIONS))}"],
        }), 400

    # ── 2. Farm Context Extraction & Validation ───────────────────────────
    # Support both multipart form fields and embedded JSON strings
    farm_raw: dict[str, Any] = {}
    
    # Check if a JSON object was passed under 'farm_context', 'soil', or 'features'
    for json_key in ["farm_context", "soil", "weather", "features"]:
        val = request.form.get(json_key)
        if val:
            try:
                parsed = json.loads(val)
                if isinstance(parsed, dict):
                    farm_raw.update(parsed)
            except Exception:
                pass

    # Direct form fields take precedence / populate missing
    for col in FEATURE_COLUMNS:
        if col in request.form and col not in farm_raw:
            farm_raw[col] = request.form[col]

    # Validate numeric features using existing ML validation logic
    cleaned_features, validation_errors = validate_input(farm_raw)
    if validation_errors:
        return jsonify({"success": False, "errors": validation_errors}), 400

    # Extract optional context fields (do NOT fabricate if missing)
    explicit_current_crop = request.form.get("current_crop", "").strip() or None
    user_question = (
        request.form.get("user_question", "").strip()
        or request.form.get("question", "").strip()
        or None
    )
    location = request.form.get("location", "").strip() or None
    season = request.form.get("season", "").strip() or None
    growth_stage = request.form.get("growth_stage", "").strip() or None

    # ── 3. Run ML Services ────────────────────────────────────────────────
    # A. Crop Recommendation ML
    crop_service = get_crop_service()
    if not crop_service.is_available:
        return jsonify({
            "success": False,
            "errors": ["Crop recommendation model unavailable. Retrain or place model files in models/."],
        }), 503

    t_crop_start = time.perf_counter()
    try:
        crop_pred = crop_service.predict(cleaned_features)
    except Exception as exc:
        return jsonify({"success": False, "errors": [f"Crop prediction error: {exc}"]}), 500
    latency_breakdown["crop_recommendation"] = round((time.perf_counter() - t_crop_start) * 1000, 2)

    # B. YOLOv8 Disease Detection ML
    disease_service = get_disease_service()
    if not disease_service.is_available:
        return jsonify({
            "success": False,
            "errors": ["YOLO disease detection model unavailable. Place best.pt in models/."],
        }), 503

    ext = Path(secure_filename(file.filename)).suffix.lower()
    save_path = UPLOAD_DIR / f"{uuid.uuid4().hex}{ext}"
    file.save(save_path)

    t_disease_start = time.perf_counter()
    try:
        disease_res = disease_service.predict(save_path)
    except Exception as exc:
        return jsonify({"success": False, "errors": [f"Disease detection error: {exc}"]}), 500
    finally:
        if save_path.exists():
            save_path.unlink(missing_ok=True)
    latency_breakdown["disease_detection"] = round((time.perf_counter() - t_disease_start) * 1000, 2)

    # ── 4. Structured ML Context & Disease Context Resolution ───────────────
    top_disease = disease_res.get("predicted_disease", "unknown")
    top_confidence = disease_res.get("confidence", 0.0)
    top_predictions = disease_res.get("top_predictions", [])

    # Parse raw disease label into (crop, disease)
    parsed_crop, parsed_disease = parse_disease_label(top_disease)

    # Strictly preserve distinction:
    # current_crop = standing plant affected by symptoms
    # recommended_crop = optimal crop recommended by ML model
    target_crop = explicit_current_crop or (parsed_crop if parsed_crop != "unknown" else None) or crop_pred.get("recommended_crop", "unknown")

    # ── 5. Context-Aware Query Builder ─────────────────────────────────────
    t_query_start = time.perf_counter()
    qb_payload: dict[str, Any] = {
        "current_crop": target_crop,
        "recommended_crop": crop_pred.get("recommended_crop"),
        "disease_predictions": top_predictions,
        "confidence": top_confidence,
        "soil": {
            "N": cleaned_features.get("N"),
            "P": cleaned_features.get("P"),
            "K": cleaned_features.get("K"),
            "ph": cleaned_features.get("ph"),
        },
        "weather": {
            "temperature": cleaned_features.get("temperature"),
            "humidity": cleaned_features.get("humidity"),
            "rainfall": cleaned_features.get("rainfall"),
        },
    }
    if location:
        qb_payload["location"] = location
    if season:
        qb_payload["season"] = season
    if growth_stage:
        qb_payload["growth_stage"] = growth_stage
    if user_question:
        qb_payload["user_question"] = user_question

    query_bundle = build_agricultural_query(qb_payload)
    primary_query = query_bundle.get("primary_query", "")
    latency_breakdown["query_building"] = round((time.perf_counter() - t_query_start) * 1000, 2)

    # ── 6. Hybrid Retrieval, Fusion, Reranking, CRAG & Evidence Validation ─
    t_retrieval_start = time.perf_counter()
    degraded_components: list[str] = []
    
    # Query upstream pipeline: Hybrid Retrieval -> Fusion -> Reranker -> CRAG -> Evidence Validation
    verified_ctx = validate_retrieval(
        query=query_bundle,
        crop=target_crop,
        disease=parsed_disease if parsed_disease != "unknown" else None,
    )
    latency_breakdown["retrieval"] = round((time.perf_counter() - t_retrieval_start) * 1000, 2)

    # Inspect degraded retrieval backends (e.g. Neo4j offline)
    retrieval_errors = verified_ctx.get("errors") or {}
    if "graph" in retrieval_errors:
        degraded_components.append("neo4j")
    if "vector" in retrieval_errors:
        degraded_components.append("vector")
    if "bm25" in retrieval_errors:
        degraded_components.append("bm25")

    # ── 7. Grounded LLM Advisory Synthesis ─────────────────────────────────
    # The LLM receives strictly: VerifiedContext + ML prediction context + user query
    # (Never receives raw retrieval or unverified candidates)
    t_llm_start = time.perf_counter()
    advisory_dict: dict[str, Any] | None = None
    degraded_reason: str | None = None

    ml_ctx = MLPredictionContext(
        crop=target_crop,
        predicted_disease=parsed_disease if parsed_disease != "unknown" else top_disease,
        confidence=top_confidence,
        alternative_predictions=top_predictions,
        farm_context={
            "current_crop": target_crop,
            "recommended_crop": crop_pred.get("recommended_crop"),
            "soil": qb_payload["soil"],
            "weather": qb_payload["weather"],
            "location": location,
            "season": season,
            "growth_stage": growth_stage,
        },
    )

    try:
        effective_user_query = user_question or primary_query
        advisory_response = generate_agricultural_advisory(
            user_query=effective_user_query,
            ml_prediction=ml_ctx,
            verified_context=verified_ctx,
        )

        advisory_dict = {
            "crop": advisory_response.crop,
            "predicted_disease": advisory_response.predicted_disease,
            "confidence": advisory_response.confidence,
            "alternative_predictions": advisory_response.alternative_predictions,
            "explanation": advisory_response.explanation,
            "symptoms": advisory_response.symptoms,
            "cause": advisory_response.cause,
            "why_it_may_occur": advisory_response.why_it_may_occur,
            "treatment": advisory_response.treatment,
            "prevention": advisory_response.prevention,
            "crop_management": advisory_response.crop_management,
            "uncertainty": advisory_response.uncertainty,
            "evidence": advisory_response.evidence,
            "citations": [
                item.get("source")
                for item in (advisory_response.evidence or [])
                if isinstance(item, dict) and item.get("source")
            ],
        }
    except Exception as exc:
        err_msg = str(exc)
        # Redact any accidental credential from error message
        for secret in [
            getattr(config, "LLM_API_KEY", ""),
            getattr(config, "GOOGLE_API_KEY", ""),
            getattr(config, "OPENROUTER_API_KEY", ""),
            getattr(config, "NEO4J_PASSWORD", ""),
        ]:
            if secret and secret in err_msg:
                err_msg = err_msg.replace(secret, "[REDACTED]")

        degraded_components.append("llm")
        degraded_reason = f"LLM unavailable: {err_msg}"
        advisory_dict = None

    latency_breakdown["llm"] = round((time.perf_counter() - t_llm_start) * 1000, 2)
    latency_breakdown["total"] = round((time.perf_counter() - t_pipeline_start) * 1000, 2)

    # ── 8. Construct Integrated Response ──────────────────────────────────
    evidence_items = [
        e.to_dict() if hasattr(e, "to_dict") else dict(e)
        for e in verified_ctx.verified_evidence
    ]

    response_payload = {
        "success": True,
        "degraded": len(degraded_components) > 0,
        "degraded_components": degraded_components,
        "degraded_reason": degraded_reason,
        # Section 13/16 convenience fields for backward compatibility
        "selected_disease": top_disease,
        "disease_confidence": top_confidence,
        "disease_predictions": top_predictions,
        "verified_evidence": evidence_items,
        "crop_recommendation": {
            "recommended_crop": crop_pred.get("recommended_crop"),
            "confidence": crop_pred.get("confidence"),
            "suitability_score": crop_pred.get("suitability_score"),
            "top_recommendations": crop_pred.get("top_recommendations", []),
            "alternatives": crop_pred.get("alternatives", []),
            "explanation": crop_pred.get("explanation", []),
        },
        "disease_detection": {
            "selected_disease": top_disease,
            "confidence": top_confidence,
            "top_predictions": top_predictions,
            "model": disease_res.get("model", {}),
        },
        "retrieval": {
            "query": primary_query,
            "intent": query_bundle.get("intent", ""),
            "verified_context_status": verified_ctx.status,
            "evidence": evidence_items,
            "rejected_evidence": [
                e.to_dict() if hasattr(e, "to_dict") else dict(e)
                for e in verified_ctx.rejected_evidence
            ],
            "degraded": "neo4j" in degraded_components,
            "degraded_components": [c for c in degraded_components if c != "llm"],
        },
        "advisory": advisory_dict,
        "latency_ms": latency_breakdown,
    }

    return jsonify(response_payload), 200


if __name__ == "__main__":
    app.run(debug=True, host="0.0.0.0", port=5000)





