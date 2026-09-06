"""Shared constants for the crop recommendation pipeline."""

from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = PROJECT_ROOT / "data"
MODELS_DIR = PROJECT_ROOT / "models"
CONFIG_DIR = PROJECT_ROOT / "config"
DOCS_DIR = PROJECT_ROOT / "docs"

DATASET_XLSX = DATA_DIR / "crop_augmented_research.xlsx"
DATASET_CSV = DATA_DIR / "crop.csv"

TARGET_COLUMN = "label"
RANDOM_SEED = 42
TEST_SIZE = 0.2
CV_FOLDS = 5

# Original features from the classic crop recommendation dataset.
ORIGINAL_FEATURES = [
    "N",
    "P",
    "K",
    "temperature",
    "humidity",
    "ph",
    "rainfall",
]

# Synthetic/derived features added during dataset augmentation.
# These are NOT direct field measurements — see docs/data_dictionary.md.
SYNTHETIC_FEATURES = [
    "soil_moisture_pct",
    "organic_carbon_g_kg",
    "electrical_conductivity_dS_m",
    "soil_temperature_c",
    "temperature_min_c",
    "temperature_max_c",
    "wind_speed_m_s",
    "solar_radiation_MJ_m2_day",
    "vpd_kPa",
    "reference_et0_mm_day",
    "total_npk",
    "npk_balance_index",
    "soil_fertility_index",
]

# Dropped due to perfect multicollinearity with organic_carbon_g_kg.
DROPPED_FEATURES = ["organic_matter_pct"]

FEATURE_COLUMNS = ORIGINAL_FEATURES + SYNTHETIC_FEATURES

MODEL_PATH = MODELS_DIR / "crop_recommendation_model.pkl"
PREPROCESSOR_PATH = MODELS_DIR / "preprocessor.pkl"
LABEL_ENCODER_PATH = MODELS_DIR / "label_encoder.pkl"
METADATA_PATH = MODELS_DIR / "model_metadata.json"
BEST_PARAMS_PATH = MODELS_DIR / "best_parameters.json"
COMPARISON_PATH = DOCS_DIR / "model_comparison.md"
