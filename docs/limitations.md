# Limitations

## Dataset limitations

1. **Synthetic features** — 13 of 20 input columns are synthetic/derived research features, not direct sensor measurements.
2. **Augmented dataset** — `crop_augmented_research.xlsx` extends the classic crop dataset; performance metrics reflect this specific distribution.
3. **Class count** — 22 crop classes with 2,200 rows (~100 samples per class on average); minority classes may be underrepresented.
4. **Feature correlation** — temperature-related variables and NPK-derived indices are highly correlated, which can inflate apparent importance.

## Model limitations

1. **No causal claims** — feature importance indicates model reliance, not agronomic causation.
2. **Probability calibration** — softmax/probability outputs are used directly; no Platt scaling or isotonic calibration was applied unless future work adds it.
3. **Geographic scope** — the dataset does not encode location/soil type metadata; recommendations may not transfer across regions.
4. **SHAP not used** — due to environment constraints, instance-level SHAP was not installed; explanations use global importances with input values.

## System limitations

1. **RAG dependency** — knowledge retrieval requires running `embeddings/create_embedding.py` to populate ChromaDB.
2. **Query Builder** — generates structured queries but does not invoke an LLM unless extended downstream.
3. **Existing modules preserved** — YOLO plant disease detection and embedding scripts remain separate from the crop recommendation pipeline.

## Ethical / research integrity

- Metrics are reported from held-out test data with stratified splitting
- No hard-coded predictions or fabricated confidence scores
- Synthetic columns are labeled in UI and documentation
- Users should validate recommendations with local agronomic expertise
