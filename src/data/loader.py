"""Dataset loading and validation utilities."""

from __future__ import annotations

from pathlib import Path
import pandas as pd

from src.utils.config import (
    CITIES_CSV_PATH,
    FEATURES_CSV_PATH,
    MASTER_CSV_PATH,
    SEASON_MAP,
)


def load_features_data(path: Path | None = None) -> pd.DataFrame:
    """Load the feature-engineered dataset with validated dates and derived season."""
    csv_path = path or FEATURES_CSV_PATH
    if not csv_path.exists():
        raise FileNotFoundError(
            f"Feature dataset not found at {csv_path}. "
            "Run src/data/prepare_dataset.py and src/data/feature_engineering.py first."
        )

    df = pd.read_csv(csv_path)
    df["date"] = pd.to_datetime(df["date"], errors="coerce")
    if df["date"].isna().any():
        raise ValueError("Invalid date values detected in feature dataset.")

    if "season" not in df.columns:
        df["season"] = df["month"].map(SEASON_MAP)

    return df.sort_values(["city", "date"]).reset_index(drop=True)


def load_master_data(path: Path | None = None) -> pd.DataFrame:
    """Load the integrated master dataset."""
    csv_path = path or MASTER_CSV_PATH
    if not csv_path.exists():
        raise FileNotFoundError(f"Master dataset not found at {csv_path}.")
    df = pd.read_csv(csv_path)
    df["date"] = pd.to_datetime(df["date"], errors="coerce")
    return df.sort_values(["city", "date"]).reset_index(drop=True)


def load_cities_data(path: Path | None = None) -> pd.DataFrame:
    """Load the city metadata reference table."""
    csv_path = path or CITIES_CSV_PATH
    if not csv_path.exists():
        raise FileNotFoundError(f"Cities reference file not found at {csv_path}.")
    return pd.read_csv(csv_path).sort_values("city").reset_index(drop=True)


def get_dataset_summary(df: pd.DataFrame) -> dict:
    """Return high-level dataset metadata for UI and diagnostics."""
    return {
        "rows": int(len(df)),
        "columns": int(df.shape[1]),
        "cities": int(df["city"].nunique()),
        "states": int(df["state"].nunique()) if "state" in df.columns else 0,
        "regions": int(df["region"].nunique()) if "region" in df.columns else 0,
        "start_date": df["date"].min().strftime("%Y-%m-%d"),
        "end_date": df["date"].max().strftime("%Y-%m-%d"),
    }
