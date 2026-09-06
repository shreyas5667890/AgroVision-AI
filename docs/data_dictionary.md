# Crop Recommendation Data Dictionary

**Dataset:** `data/crop_augmented_research.xlsx` (exported to `data/crop.csv`)  
**Rows:** 2,200  
**Columns:** 22  
**Target:** `label` (22 crop classes)  
**Duplicates:** 0  
**Missing values:** None observed in the source file

## Important note on synthetic features

This dataset extends the classic crop recommendation dataset (N, P, K, temperature, humidity, pH, rainfall) with **synthetic/derived research features**. These columns were augmented for research experimentation and **must not be presented as direct field measurements**.

---

## Columns

| Column | Type | Meaning | Unit | Role | Origin |
|--------|------|---------|------|------|--------|
| N | int64 | Nitrogen content in soil | kg/ha | Input | Original |
| P | int64 | Phosphorus content in soil | kg/ha | Input | Original |
| K | int64 | Potassium content in soil | kg/ha | Input | Original |
| temperature | float64 | Mean air temperature | °C | Input | Original |
| humidity | float64 | Relative humidity | % | Input | Original |
| ph | float64 | Soil pH | pH | Input | Original |
| rainfall | float64 | Rainfall | mm | Input | Original |
| label | object | Recommended crop class | — | **Target** | Original |
| soil_moisture_pct | float64 | Volumetric soil moisture estimate | % | Input | **Synthetic/derived** |
| organic_carbon_g_kg | float64 | Soil organic carbon | g/kg | Input | **Synthetic/derived** |
| organic_matter_pct | float64 | Soil organic matter | % | Dropped (perfect correlation with organic carbon) | **Synthetic/derived** |
| electrical_conductivity_dS_m | float64 | Soil salinity proxy | dS/m | Input | **Synthetic/derived** |
| soil_temperature_c | float64 | Soil temperature | °C | Input | **Synthetic/derived** |
| temperature_min_c | float64 | Daily minimum temperature | °C | Input | **Synthetic/derived** |
| temperature_max_c | float64 | Daily maximum temperature | °C | Input | **Synthetic/derived** |
| wind_speed_m_s | float64 | Wind speed | m/s | Input | **Synthetic/derived** |
| solar_radiation_MJ_m2_day | float64 | Solar radiation | MJ/m²/day | Input | **Synthetic/derived** |
| vpd_kPa | float64 | Vapour pressure deficit | kPa | Input | **Synthetic/derived** |
| reference_et0_mm_day | float64 | Reference evapotranspiration | mm/day | Input | **Synthetic/derived** |
| total_npk | int64 | Sum of N + P + K | kg/ha | Input | **Synthetic/derived** |
| npk_balance_index | float64 | NPK balance ratio index | index | Input | **Synthetic/derived** |
| soil_fertility_index | float64 | Composite soil fertility score | index | Input | **Synthetic/derived** |

## Target classes (22)

apple, banana, blackgram, chickpea, coconut, coffee, cotton, grapes, jute, kidneybeans, lentil, maize, mango, mothbeans, mungbean, muskmelon, orange, papaya, pigeonpeas, pomegranate, rice, watermelon

## Preprocessing decisions

- `organic_matter_pct` removed due to perfect correlation (1.0) with `organic_carbon_g_kg`
- All remaining numeric inputs scaled with `StandardScaler` inside a sklearn `Pipeline`
- Median imputation configured for robustness (no missing values currently)

## Correlation highlights

- `temperature`, `soil_temperature_c`, `temperature_min_c`, `temperature_max_c` are highly correlated (>0.95)
- `total_npk`, `npk_balance_index`, and `soil_fertility_index` are strongly related to N, P, K
- `organic_carbon_g_kg` and `organic_matter_pct` are perfectly correlated

These relationships are documented to avoid overstating independent evidence from correlated synthetic features.
