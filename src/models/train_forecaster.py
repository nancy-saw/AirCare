"""Chronological training and evaluation of next-day air pollution forecasters."""

from __future__ import annotations

import json
from pathlib import Path
import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import GradientBoostingRegressor, RandomForestRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

from src.data.loader import load_features_data
from src.features.lag_features import TARGET_COLS, build_forecasting_features
from src.utils.config import EVALUATION_DIR, MODELS_DIR

VAL_START_DATE = pd.Timestamp("2025-07-01")
TEST_START_DATE = pd.Timestamp("2026-01-01")


def compute_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> dict[str, float]:
    """Compute MAE, RMSE, and R^2 regression metrics."""
    mae = float(mean_absolute_error(y_true, y_pred))
    rmse = float(np.sqrt(mean_squared_error(y_true, y_pred)))
    r2 = float(r2_score(y_true, y_pred))
    return {"mae": round(mae, 3), "rmse": round(rmse, 3), "r2": round(r2, 4)}


def chronological_split(
    df: pd.DataFrame,
    val_start: pd.Timestamp = VAL_START_DATE,
    test_start: pd.Timestamp = TEST_START_DATE,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Split dataset strictly chronologically into train, validation, and test sets."""
    train = df[df["date"] < val_start].copy()
    val = df[(df["date"] >= val_start) & (df["date"] < test_start)].copy()
    test = df[df["date"] >= test_start].copy()
    return train, val, test


def train_and_evaluate_target(
    raw_df: pd.DataFrame,
    target_col: str,
    models_dir: Path = MODELS_DIR,
    eval_dir: Path = EVALUATION_DIR,
) -> dict:
    """Train Persistence, Random Forest, and Gradient Boosting models for a target."""
    models_dir.mkdir(parents=True, exist_ok=True)
    eval_dir.mkdir(parents=True, exist_ok=True)

    feat_df, feature_cols = build_forecasting_features(raw_df, target_col=target_col)
    train_df, val_df, test_df = chronological_split(feat_df)

    X_train, y_train = train_df[feature_cols], train_df[target_col].values
    X_val, y_val = val_df[feature_cols], val_df[target_col].values
    X_test, y_test = test_df[feature_cols], test_df[target_col].values

    # Persistence baseline: y_hat(t) = y(t-1)
    lag1_col = f"{target_col}_lag1"
    val_pred_persist = val_df[lag1_col].values
    test_pred_persist = test_df[lag1_col].values

    results = {
        "target": target_col,
        "feature_columns": feature_cols,
        "splits": {
            "train": {
                "rows": int(len(train_df)),
                "start": train_df["date"].min().strftime("%Y-%m-%d"),
                "end": train_df["date"].max().strftime("%Y-%m-%d"),
            },
            "validation": {
                "rows": int(len(val_df)),
                "start": val_df["date"].min().strftime("%Y-%m-%d"),
                "end": val_df["date"].max().strftime("%Y-%m-%d"),
            },
            "test": {
                "rows": int(len(test_df)),
                "start": test_df["date"].min().strftime("%Y-%m-%d"),
                "end": test_df["date"].max().strftime("%Y-%m-%d"),
            },
        },
        "models": {
            "persistence_baseline": {
                "validation": compute_metrics(y_val, val_pred_persist),
                "test": compute_metrics(y_test, test_pred_persist),
            }
        },
    }

    rf_model = RandomForestRegressor(
        n_estimators=120,
        max_depth=14,
        min_samples_leaf=5,
        n_jobs=-1,
        random_state=42,
    )
    rf_model.fit(X_train, y_train)
    val_pred_rf = rf_model.predict(X_val)
    test_pred_rf = rf_model.predict(X_test)
    results["models"]["random_forest"] = {
        "validation": compute_metrics(y_val, val_pred_rf),
        "test": compute_metrics(y_test, test_pred_rf),
    }

    gb_model = GradientBoostingRegressor(
        n_estimators=150,
        learning_rate=0.06,
        max_depth=4,
        subsample=0.85,
        random_state=42,
    )
    gb_model.fit(X_train, y_train)
    val_pred_gb = gb_model.predict(X_val)
    test_pred_gb = gb_model.predict(X_test)
    results["models"]["gradient_boosting"] = {
        "validation": compute_metrics(y_val, val_pred_gb),
        "test": compute_metrics(y_test, test_pred_gb),
    }

    # Save models and feature metadata
    joblib.dump(
        {"model": rf_model, "feature_cols": feature_cols, "target_col": target_col},
        models_dir / f"random_forest_{target_col}.joblib",
        compress=3,
    )
    joblib.dump(
        {"model": gb_model, "feature_cols": feature_cols, "target_col": target_col},
        models_dir / f"gradient_boosting_{target_col}.joblib",
        compress=3,
    )

    # Save test predictions for actual vs predicted visualization
    test_preds_df = pd.DataFrame(
        {
            "date": test_df["date"].dt.strftime("%Y-%m-%d"),
            "city": test_df["city"].values,
            "actual": y_test,
            "persistence": np.round(test_pred_persist, 2),
            "random_forest": np.round(test_pred_rf, 2),
            "gradient_boosting": np.round(test_pred_gb, 2),
        }
    )
    test_preds_df.to_csv(eval_dir / f"test_predictions_{target_col}.csv", index=False)

    with open(eval_dir / f"metrics_{target_col}.json", "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2)

    return results


def train_all() -> dict:
    """Train and evaluate models for all supported forecasting targets."""
    raw_df = load_features_data()
    summary = {}
    for target_col in TARGET_COLS:
        print(f"Training forecasters for target: {target_col}...")
        res = train_and_evaluate_target(raw_df, target_col)
        summary[target_col] = res
        for model_name, metrics in res["models"].items():
            print(f"  {model_name} | Test: {metrics['test']}")
    return summary


if __name__ == "__main__":
    train_all()
