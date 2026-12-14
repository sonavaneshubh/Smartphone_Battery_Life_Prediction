from __future__ import annotations

from functools import lru_cache
from pathlib import Path
from typing import Any

import joblib
import pandas as pd
import streamlit as st

from .config import (
    ACTUAL_VS_PREDICTED_PATH,
    FINAL_METRICS_PATH,
    MODEL_COMPARISON_PATH,
    MODEL_PATH,
    PROCESSED_DATA_PATH,
    RAW_DATA_PATH,
    UNSEEN_PREDICTIONS_PATH,
    UNSEEN_VALIDATION_PATH,
)


def _mtime(path: Path) -> int:
    return path.stat().st_mtime_ns if path.exists() else -1


@st.cache_resource(show_spinner=False)
def load_model(path_str: str, modified: int) -> Any:
    path = Path(path_str)
    if not path.exists():
        raise FileNotFoundError(f"Model file not found: {path}")
    return joblib.load(path)


def get_model() -> Any:
    return load_model(str(MODEL_PATH), _mtime(MODEL_PATH))


@st.cache_data(show_spinner=False)
def load_raw_workbook(path_str: str, modified: int) -> dict[str, pd.DataFrame]:
    path = Path(path_str)
    if not path.exists():
        raise FileNotFoundError(f"Raw dataset not found: {path}")
    return pd.read_excel(path, sheet_name=None)


def get_raw_workbook() -> dict[str, pd.DataFrame]:
    return load_raw_workbook(str(RAW_DATA_PATH), _mtime(RAW_DATA_PATH))


@st.cache_data(show_spinner=False)
def load_processed_data(path_str: str, modified: int) -> pd.DataFrame:
    path = Path(path_str)
    if not path.exists():
        raise FileNotFoundError(f"Processed dataset not found: {path}")
    df = pd.read_csv(path)
    return df


def get_processed_data() -> pd.DataFrame:
    return load_processed_data(str(PROCESSED_DATA_PATH), _mtime(PROCESSED_DATA_PATH))


@st.cache_data(show_spinner=False)
def load_csv_optional(path_str: str, modified: int) -> pd.DataFrame | None:
    path = Path(path_str)
    if not path.exists():
        return None
    return pd.read_csv(path)


def get_final_metrics() -> pd.DataFrame | None:
    return load_csv_optional(str(FINAL_METRICS_PATH), _mtime(FINAL_METRICS_PATH))


def get_model_comparison() -> pd.DataFrame | None:
    return load_csv_optional(str(MODEL_COMPARISON_PATH), _mtime(MODEL_COMPARISON_PATH))


def get_unseen_validation() -> pd.DataFrame | None:
    return load_csv_optional(str(UNSEEN_VALIDATION_PATH), _mtime(UNSEEN_VALIDATION_PATH))


def get_actual_vs_predicted() -> pd.DataFrame | None:
    return load_csv_optional(str(ACTUAL_VS_PREDICTED_PATH), _mtime(ACTUAL_VS_PREDICTED_PATH))


def get_unseen_predictions() -> pd.DataFrame | None:
    return load_csv_optional(str(UNSEEN_PREDICTIONS_PATH), _mtime(UNSEEN_PREDICTIONS_PATH))


def get_devices() -> pd.DataFrame:
    wb = get_raw_workbook()
    if "devices" not in wb:
        raise KeyError("Expected 'devices' sheet in raw workbook.")
    return wb["devices"].copy()


def get_sessions() -> pd.DataFrame | None:
    wb = get_raw_workbook()
    return wb.get("sessions").copy() if "sessions" in wb else None
