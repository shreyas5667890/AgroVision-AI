# System Architecture

```text
                 USER INPUT
                     │
                     ▼
          ┌─────────────────────┐
          │  INPUT VALIDATION    │  ml/validation.py + config/feature_ranges.json
          └──────────┬──────────┘
                     │
                     ▼
          ┌─────────────────────┐
          │ DATA PREPROCESSING  │  ml/preprocessing.py → models/preprocessor.pkl
          └──────────┬──────────┘
                     │
                     ▼
          ┌─────────────────────┐
          │   ML MODEL          │  ml/train.py → models/crop_recommendation_model.pkl
          └──────────┬──────────┘
                     │
                     ▼
          ┌─────────────────────┐
          │ CROP RECOMMENDATION │  ml/predict.py
          └──────────┬──────────┘
                     │
          ┌──────────┼───────────┐
          ▼          ▼           ▼
       Crop       Confidence   Top-3
          │          │           │
          └──────────┼───────────┘
                     ▼
             EXPLAINABILITY
                     │
                     ▼
             STRUCTURED OUTPUT
                     │
                     ▼
              QUERY BUILDER        retrieval/query_builder.py
                     │
                     ▼
             EXISTING RAG SYSTEM   llm/rag_service.py + embeddings/create_embedding.py
```

## Components

| Layer | Path | Role |
|-------|------|------|
| Frontend | `templates/`, `static/` | User input & results UI |
| API | `app.py` | Flask routes |
| ML training | `ml/train.py` | Model comparison & tuning |
| ML inference | `ml/predict.py` | Prediction + explainability |
| Validation | `ml/validation.py` | Input range checks |
| Query Builder | `retrieval/query_builder.py` | ML → RAG query bridge |
| RAG | `llm/rag_service.py` | ChromaDB retrieval |
| Embeddings | `embeddings/create_embedding.py` | Existing PDF indexing (preserved) |
| YOLO disease | `models/Yolo_model_traning.py` | Existing plant disease module (preserved) |

## Integration contract

The ML module emits `query_builder_payload` which conforms to the Query Builder input schema:

```json
{
  "crop": "rice",
  "confidence": 0.87,
  "top_alternatives": ["maize", "cotton"],
  "soil": { "nitrogen": 90, "phosphorus": 42, "potassium": 43, "ph": 6.5 },
  "weather": { "temperature": 25.5, "humidity": 80, "rainfall": 200 },
  "important_features": ["rainfall", "N", "ph"]
}
```

## API endpoints

- `POST /api/crop-recommendation/predict` — ML inference
- `POST /api/query-builder/generate` — structured query generation
- `POST /api/rag/retrieve` — knowledge retrieval
- `GET /api/health` — service status
