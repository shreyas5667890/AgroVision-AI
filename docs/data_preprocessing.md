# Data Preprocessing

## Pipeline overview

The preprocessing pipeline is implemented in `ml/preprocessing.py` using sklearn `ColumnTransformer` + `Pipeline`.

### Steps

1. **Column selection** — 20 input features (7 original + 13 synthetic), target `label`
2. **Drop redundant column** — `organic_matter_pct` excluded (perfect correlation with organic carbon)
3. **Median imputation** — applied to numeric columns (robust default; dataset currently has no missing values)
4. **Standard scaling** — zero mean, unit variance scaling fit on training data only

## Leakage prevention

- Train/test split occurs **before** fitting the preprocessor
- Cross-validation uses the training fold only when evaluating candidate models
- Hyperparameter tuning reuses stratified CV on training data
- Target column `label` is never included in feature columns

## Reproducibility

- Random seed: `42`
- Test size: `20%` stratified split
- Preprocessor persisted to `models/preprocessor.pkl`

## Feature groups

### Original (field-aligned) features
N, P, K, temperature, humidity, ph, rainfall

### Synthetic/derived features
soil_moisture_pct, organic_carbon_g_kg, electrical_conductivity_dS_m, soil_temperature_c, temperature_min_c, temperature_max_c, wind_speed_m_s, solar_radiation_MJ_m2_day, vpd_kPa, reference_et0_mm_day, total_npk, npk_balance_index, soil_fertility_index

These synthetic columns must be labeled as derived in all user-facing outputs.
