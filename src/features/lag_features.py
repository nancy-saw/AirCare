"""Leak-free per-city lag and rolling feature construction for next-day forecasting."""

from __future__ import annotations

import pandas as pd

TARGET_COLS = ("india_aqi_pm", "pm2_5_mean")

CALENDAR_FEATURES = [
    "month_sin",
    "month_cos",
    "day_of_year_sin",
    "day_of_year_cos",
    "is_weekend",
]

STATIC_CITY_FEATURES = [
    "latitude",
    "longitude",
    "elevation_m",
]

WEATHER_LAG_SOURCES = [
    "temperature_2m_mean",
    "temperature_range_c",
    "relative_humidity_2m_mean",
    "wind_speed_10m_max",
    "precipitation_sum",
]


def build_forecasting_features(
    df: pd.DataFrame,
    target_col: str = "india_aqi_pm",
) -> tuple[pd.DataFrame, list[str]]:
    """Construct per-city lag (1, 3, 7 day) and rolling features without target leakage.

    All lag and rolling features are strictly shifted by at least 1 day so that
    predicting day `t` only uses pollution and weather information from `<= t-1`,
    plus known calendar/city attributes for day `t`.
    """
    if target_col not in TARGET_COLS:
        raise ValueError(f"Unsupported target '{target_col}'. Choose from {TARGET_COLS}.")

    work = df.sort_values(["city", "date"]).copy()
    grp = work.groupby("city", group_keys=False)

    # Target lags (1, 2, 3, 7 days)
    lag_cols: list[str] = []
    for lag in (1, 2, 3, 7):
        col_name = f"{target_col}_lag{lag}"
        work[col_name] = grp[target_col].shift(lag)
        lag_cols.append(col_name)

    # Shifted rolling statistics (3-day and 7-day windows ending at t-1)
    shifted = grp[target_col].shift(1)
    work[f"{target_col}_roll_mean_3"] = (
        shifted.groupby(work["city"]).rolling(3, min_periods=3).mean().reset_index(level=0, drop=True)
    )
    work[f"{target_col}_roll_std_3"] = (
        shifted.groupby(work["city"]).rolling(3, min_periods=3).std().reset_index(level=0, drop=True)
    )
    work[f"{target_col}_roll_mean_7"] = (
        shifted.groupby(work["city"]).rolling(7, min_periods=7).mean().reset_index(level=0, drop=True)
    )
    work[f"{target_col}_roll_std_7"] = (
        shifted.groupby(work["city"]).rolling(7, min_periods=7).std().reset_index(level=0, drop=True)
    )
    lag_cols.extend([
        f"{target_col}_roll_mean_3",
        f"{target_col}_roll_std_3",
        f"{target_col}_roll_mean_7",
        f"{target_col}_roll_std_7",
    ])

    # Cross-pollutant lag-1 (available at prediction time t-1)
    secondary_col = "pm2_5_mean" if target_col == "india_aqi_pm" else "india_aqi_pm"
    sec_lag_name = f"{secondary_col}_lag1"
    work[sec_lag_name] = grp[secondary_col].shift(1)
    work["pm10_mean_lag1"] = grp["pm10_mean"].shift(1)
    work["no2_mean_lag1"] = grp["no2_mean"].shift(1)
    lag_cols.extend([sec_lag_name, "pm10_mean_lag1", "no2_mean_lag1"])

    # Previous-day weather (lag-1, genuinely available at prediction time)
    weather_lag_cols: list[str] = []
    for w_col in WEATHER_LAG_SOURCES:
        w_lag = f"{w_col}_lag1"
        work[w_lag] = grp[w_col].shift(1)
        weather_lag_cols.append(w_lag)

    feature_cols = lag_cols + weather_lag_cols + CALENDAR_FEATURES + STATIC_CITY_FEATURES

    # Drop rows without full 7-day lag history
    work = work.dropna(subset=feature_cols + [target_col]).reset_index(drop=True)
    return work, feature_cols
