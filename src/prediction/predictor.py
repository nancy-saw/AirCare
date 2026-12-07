"""Inference and evaluation retrieval service for trained pollution forecasters."""

from __future__ import annotations

import json
from pathlib import Path
import joblib
import numpy as np
import pandas as pd

from src.features.lag_features import CALENDAR_FEATURES, STATIC_CITY_FEATURES, WEATHER_LAG_SOURCES
from src.utils.config import EVALUATION_DIR, MODELS_DIR

SUPPORTED_MODELS = ("random_forest", "gradient_boosting")
SUPPORTED_HORIZONS = (1, 3, 7)


def get_model_evaluation_summary(
    target_col: str = "india_aqi_pm",
    eval_dir: Path = EVALUATION_DIR,
) -> dict:
    """Load saved evaluation metrics JSON for a target."""
    metrics_path = eval_dir / f"metrics_{target_col}.json"
    if not metrics_path.exists():
        raise FileNotFoundError(
            f"Evaluation metrics not found at {metrics_path}. Run src/models/train_forecaster.py first."
        )
    with open(metrics_path, "r", encoding="utf-8") as f:
        return json.load(f)


def get_test_predictions(
    target_col: str = "india_aqi_pm",
    city: str | None = None,
    eval_dir: Path = EVALUATION_DIR,
) -> pd.DataFrame:
    """Load test-period actual vs predicted values, optionally filtered by city."""
    preds_path = eval_dir / f"test_predictions_{target_col}.csv"
    if not preds_path.exists():
        raise FileNotFoundError(
            f"Test predictions not found at {preds_path}. Run src/models/train_forecaster.py first."
        )
    df = pd.read_csv(preds_path)
    df["date"] = pd.to_datetime(df["date"])
    if city:
        df = df[df["city"] == city].copy()
    return df.sort_values("date").reset_index(drop=True)


def _load_bundle(model_name: str, target_col: str, models_dir: Path = MODELS_DIR) -> dict:
    if model_name not in SUPPORTED_MODELS:
        raise ValueError(f"Unsupported model '{model_name}'. Choose from {SUPPORTED_MODELS}.")
    bundle_path = models_dir / f"{model_name}_{target_col}.joblib"
    if not bundle_path.exists():
        raise FileNotFoundError(
            f"Model artifact not found at {bundle_path}. Run src/models/train_forecaster.py first."
        )
    return joblib.load(bundle_path)


def _calendar_features_for_date(dt: pd.Timestamp) -> dict[str, float | int]:
    month = dt.month
    doy = dt.dayofyear
    return {
        "month_sin": float(np.sin(2 * np.pi * month / 12)),
        "month_cos": float(np.cos(2 * np.pi * month / 12)),
        "day_of_year_sin": float(np.sin(2 * np.pi * doy / 365.25)),
        "day_of_year_cos": float(np.cos(2 * np.pi * doy / 365.25)),
        "is_weekend": int(dt.dayofweek >= 5),
    }


def predict_city_horizon(
    df: pd.DataFrame,
    city: str,
    target_col: str = "india_aqi_pm",
    model_name: str = "random_forest",
    horizon_days: int = 1,
    models_dir: Path = MODELS_DIR,
) -> dict:
    """Generate 1-day (or recursive 3/7-day) forecast for a city using latest observed history.

    For Random Forest, uncertainty bounds (10th-90th percentile and std) are computed
    across individual decision trees. For Gradient Boosting, uncertainty is estimated
    from test-set RMSE scaled by sqrt(step). Multi-day horizons (>1) use recursive
    predictions and hold weather/cross-pollutants at latest observed values, which
    increases uncertainty.
    """
    if horizon_days not in SUPPORTED_HORIZONS:
        raise ValueError(f"Horizon must be one of {SUPPORTED_HORIZONS}.")

    city_df = df[df["city"] == city].sort_values("date").copy()
    if len(city_df) < 7:
        raise ValueError(f"At least 7 days of history required for '{city}'.")

    bundle = _load_bundle(model_name, target_col, models_dir=models_dir)
    model = bundle["model"]
    feature_cols: list[str] = bundle["feature_cols"]

    # Also load RF bundle if needed for tree-spread uncertainty when GB is selected?
    # Better: use RF tree percentiles for RF, and test RMSE for GB.
    test_rmse = None
    try:
        metrics = get_model_evaluation_summary(target_col)
        test_rmse = metrics["models"][model_name]["test"]["rmse"]
    except FileNotFoundError:
        test_rmse = 10.0

    history_vals = list(city_df[target_col].tail(7).astype(float).values)
    latest_row = city_df.iloc[-1]
    last_date = pd.Timestamp(latest_row["date"])

    secondary_col = "pm2_5_mean" if target_col == "india_aqi_pm" else "india_aqi_pm"
    static_vals = {col: float(latest_row[col]) for col in STATIC_CITY_FEATURES}
    latest_weather_lags = {f"{col}_lag1": float(latest_row[col]) for col in WEATHER_LAG_SOURCES}
    latest_cross = {
        f"{secondary_col}_lag1": float(latest_row[secondary_col]),
        "pm10_mean_lag1": float(latest_row["pm10_mean"]),
        "no2_mean_lag1": float(latest_row["no2_mean"]),
    }

    forecasts = []
    for step in range(1, horizon_days + 1):
        target_date = last_date + pd.Timedelta(days=step)
        row_dict: dict[str, float | int] = {}

        # Target lags from rolling history buffer
        row_dict[f"{target_col}_lag1"] = history_vals[-1]
        row_dict[f"{target_col}_lag2"] = history_vals[-2]
        row_dict[f"{target_col}_lag3"] = history_vals[-3]
        row_dict[f"{target_col}_lag7"] = history_vals[-7]

        last3 = np.array(history_vals[-3:], dtype=float)
        last7 = np.array(history_vals[-7:], dtype=float)
        row_dict[f"{target_col}_roll_mean_3"] = float(np.mean(last3))
        row_dict[f"{target_col}_roll_std_3"] = float(np.std(last3, ddof=1))
        row_dict[f"{target_col}_roll_mean_7"] = float(np.mean(last7))
        row_dict[f"{target_col}_roll_std_7"] = float(np.std(last7, ddof=1))

        row_dict.update(latest_cross)
        row_dict.update(latest_weather_lags)
        row_dict.update(_calendar_features_for_date(target_date))
        row_dict.update(static_vals)

        X_row = pd.DataFrame([row_dict])[feature_cols]
        pred = float(max(0.0, model.predict(X_row)[0]))

        if model_name == "random_forest" and hasattr(model, "estimators_"):
            tree_preds = np.array([max(0.0, est.predict(X_row.values)[0]) for est in model.estimators_])
            lower = float(np.percentile(tree_preds, 10))
            upper = float(np.percentile(tree_preds, 90))
            # Widen slightly for recursive steps
            if step > 1:
                half = (upper - lower) / 2.0 * np.sqrt(step)
                lower = max(0.0, pred - half)
                upper = pred + half
        else:
            margin = 1.28 * float(test_rmse) * np.sqrt(step)
            lower = max(0.0, pred - margin)
            upper = pred + margin

        forecasts.append(
            {
                "step": step,
                "date": target_date.strftime("%Y-%m-%d"),
                "predicted": round(float(pred), 2),
                "lower_bound": round(float(lower), 2),
                "upper_bound": round(float(upper), 2),
            }
        )
        history_vals.append(pred)

    return {
        "city": city,
        "target": target_col,
        "model": model_name,
        "horizon_days": horizon_days,
        "last_observed_date": last_date.strftime("%Y-%m-%d"),
        "last_observed_value": round(float(latest_row[target_col]), 2),
        "is_recursive": horizon_days > 1,
        "note": (
            "Next-day forecast uses observed historical lags and previous-day weather."
            if horizon_days == 1
            else "Multi-day horizon uses recursive predictions and holds weather/cross-pollutants at latest observed values; uncertainty grows with horizon."
        ),
        "forecasts": forecasts,
    }
