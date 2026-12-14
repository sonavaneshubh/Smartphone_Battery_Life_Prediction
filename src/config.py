from __future__ import annotations

from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = BASE_DIR / "data"
RAW_DATA_PATH = DATA_DIR / "raw" / "data.xlsx"
PROCESSED_DATA_PATH = DATA_DIR / "processed" / "processed_battery_data.csv"
MODELS_DIR = BASE_DIR / "models"
MODEL_PATH = MODELS_DIR / "battery_prediction_model.pkl"
FINAL_METRICS_PATH = MODELS_DIR / "final_model_metrics.csv"
MODEL_COMPARISON_PATH = MODELS_DIR / "model_comparison.csv"
UNSEEN_VALIDATION_PATH = MODELS_DIR / "unseen_device_validation.csv"
ACTUAL_VS_PREDICTED_PATH = MODELS_DIR / "actual_vs_predicted.csv"
UNSEEN_PREDICTIONS_PATH = MODELS_DIR / "unseen_device_predictions.csv"

APP_TITLE = "Smartphone Battery Intelligence"
TARGET_COLUMN = "battery_drain_pct_per_hour"
ID_COLUMNS = ["scenario_id", "device_id"]
FEATURE_COLUMNS = [
    "battery_rated_capacity_mah",
    "battery_health_soh_pct",
    "brightness_pct",
    "battery_temp_c",
    "cpu_util_pct",
    "background_app_count_proxy",
    "network_type",
    "location_service_01",
]
NUMERIC_FEATURES = [
    "battery_rated_capacity_mah",
    "battery_health_soh_pct",
    "brightness_pct",
    "battery_temp_c",
    "cpu_util_pct",
    "background_app_count_proxy",
    "location_service_01",
]
CATEGORICAL_FEATURES = ["network_type"]
