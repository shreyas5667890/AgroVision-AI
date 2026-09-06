# Model Evaluation

Evaluation metrics are generated automatically during training (`ml/train.py`) and stored in `models/model_metadata.json`.

## Final selected model: Random Forest

Hyperparameter tuning via `RandomizedSearchCV` (8 iterations, 5-fold stratified CV, scoring=`f1_macro`).

| Metric | Value |
|--------|-------|
| Accuracy | 0.9909 |
| Precision (macro) | 0.9919 |
| Recall (macro) | 0.9909 |
| Macro F1 | 0.9910 |
| Weighted F1 | 0.9910 |
| CV Macro F1 (final tuned model) | 0.9937 |
| ROC-AUC (OvR, weighted) | 1.0000 |

**Best hyperparameters** (`models/best_parameters.json`):
- `n_estimators`: 300
- `max_depth`: 30
- `min_samples_split`: 8
- `min_samples_leaf`: 1

## Metrics computed

For each candidate model on the held-out test set:

- Accuracy
- Precision (macro & weighted)
- Recall (macro & weighted)
- F1-score (macro & weighted)
- Confusion matrix
- Classification report
- ROC-AUC (one-vs-rest, weighted) when computable
- 5-fold cross-validated macro F1 on training data

See full comparison in `docs/model_comparison.md`.

## Model selection policy

Models are ranked by:

1. **Macro F1** (primary — treats all 22 crop classes equally)
2. **CV macro F1 mean** (generalization indicator)
3. **Accuracy** (secondary)

This avoids selecting models that only perform well on majority classes.

## Scoring definitions

- **Model confidence** = predicted probability of the recommended class (`predict_proba`)
- **Suitability score** = confidence × 100 (documented transparent formula)

These are distinct concepts in the API response, even though the numeric values are related by a scale factor.

## Explainability

Tree-based models expose `feature_importances_`. Logistic regression uses mean absolute coefficients. Influence labels (High/Moderate/Low) are derived from relative importance ratios — not fabricated narratives.

## Note on high accuracy

Test accuracy near 99% reflects the augmented dataset structure (100 samples per crop class, synthetic features correlated with crop labels). See `docs/limitations.md` — metrics are reported honestly from held-out data but should not be extrapolated to real-world field performance without external validation.
