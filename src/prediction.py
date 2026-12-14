from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd

from .config import CATEGORICAL_FEATURES, FEATURE_COLUMNS, NUMERIC_FEATURES, TARGET_COLUMN


@dataclass
class ValidationResult:
    ok: bool
    errors: list[str]
    warnings: list[str]
    cleaned: dict[str, Any]


def get_expected_columns(model: Any) -> list[str]:
    if hasattr(model, "feature_names_in_"):
        return [str(c) for c in model.feature_names_in_]
    return FEATURE_COLUMNS.copy()


def validate_inputs(payload: dict[str, Any], processed_df: pd.DataFrame, network_options: list[str]) -> ValidationResult:
    errors: list[str] = []
    warnings: list[str] = []
    cleaned: dict[str, Any] = {}

    required = FEATURE_COLUMNS
    missing = [k for k in required if k not in payload]
    if missing:
        errors.append(f"Missing required inputs: {', '.join(missing)}")
        return ValidationResult(False, errors, warnings, cleaned)

    # Numeric validation using observed ranges where available.
    ranges = {
        "battery_rated_capacity_mah": (1000.0, 15000.0),
        "battery_health_soh_pct": (1.0, 100.0),
        "brightness_pct": (0.0, 100.0),
        "battery_temp_c": (-10.0, 80.0),
        "cpu_util_pct": (0.0, 100.0),
        "background_app_count_proxy": (0.0, 200.0),
        "location_service_01": (0.0, 1.0),
    }

    for col in NUMERIC_FEATURES:
        raw = payload[col]
        try:
            val = float(raw)
        except Exception:
            errors.append(f"{col} must be a number.")
            continue
        if not np.isfinite(val):
            errors.append(f"{col} must be a finite number.")
            continue
        lo, hi = ranges.get(col, (-np.inf, np.inf))
        if not (lo <= val <= hi):
            errors.append(f"{col} must be between {lo:g} and {hi:g}.")
            continue
        if col in ("background_app_count_proxy", "location_service_01"):
            if not float(val).is_integer():
                errors.append(f"{col} must be an integer.")
                continue
            cleaned[col] = int(val)
        else:
            cleaned[col] = val

    # Observed-range warnings
    for col in NUMERIC_FEATURES:
        if col in cleaned and col in processed_df.columns:
            obs_min = float(processed_df[col].min())
            obs_max = float(processed_df[col].max())
            val = float(cleaned[col])
            if val < obs_min or val > obs_max:
                warnings.append(f"{col}={val:g} is outside observed range ({obs_min:g}–{obs_max:g}).")

    net = str(payload.get("network_type", "")).strip()
    if not net:
        errors.append("network_type is required.")
    elif network_options and net not in network_options:
        errors.append(f"network_type must be one of: {', '.join(network_options)}.")
    else:
        cleaned["network_type"] = net
        if "network_type" in processed_df.columns:
            known = set(processed_df["network_type"].dropna().astype(str).unique())
            if net not in known:
                warnings.append(f"network_type '{net}' was not seen in processed training data.")

    # Logical consistency warnings
    if cleaned.get("battery_health_soh_pct", 100) < 60:
        warnings.append("Battery health below 60% is unusual and may reduce prediction reliability.")
    if cleaned.get("cpu_util_pct", 0) > 90 and cleaned.get("battery_temp_c", 0) < 15:
        warnings.append("Very high CPU with very low temperature is an uncommon combination.")

    return ValidationResult(len(errors) == 0, errors, warnings, cleaned)


def build_input_frame(model: Any, cleaned: dict[str, Any]) -> pd.DataFrame:
    cols = get_expected_columns(model)
    row = {c: cleaned.get(c) for c in cols}
    # Ensure numeric dtype where appropriate
    for c in NUMERIC_FEATURES:
        if c in row and row[c] is not None:
            row[c] = float(row[c]) if c not in ("background_app_count_proxy", "location_service_01") else int(row[c])
    return pd.DataFrame([row], columns=cols)


def predict_drain(model: Any, input_df: pd.DataFrame) -> float:
    pred = model.predict(input_df)
    value = float(np.asarray(pred).ravel()[0])
    if not np.isfinite(value):
        raise ValueError("Model returned a non-finite prediction.")
    if value <= 0:
        raise ValueError("Model returned a non-positive drain prediction.")
    return value


def estimate_life_minutes(current_pct: float, threshold_pct: float, drain_pct_per_hour: float) -> float:
    if drain_pct_per_hour <= 0:
        raise ValueError("Drain must be positive.")
    if current_pct <= threshold_pct:
        return 0.0
    hours = (current_pct - threshold_pct) / drain_pct_per_hour
    return max(0.0, hours * 60.0)


def format_duration(minutes: float) -> str:
    mins = int(round(max(0.0, minutes)))
    h, m = divmod(mins, 60)
    return f"{h} hr {m} min"


def check_range_coverage(input_df: pd.DataFrame, processed_df: pd.DataFrame) -> list[str]:
    msgs = []
    for col in input_df.columns:
        if col not in processed_df.columns:
            continue
        if pd.api.types.is_numeric_dtype(processed_df[col]):
            lo = float(processed_df[col].min())
            hi = float(processed_df[col].max())
            val = float(input_df[col].iloc[0])
            if val < lo or val > hi:
                msgs.append(f"{col}: {val:g} (observed {lo:g}–{hi:g})")
    return msgs
