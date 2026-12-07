
import pandas as pd
import numpy as np
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]

INPUT_PATH = PROJECT_ROOT / "data" / "processed" / "air_pollution_master.csv"
OUTPUT_PATH = PROJECT_ROOT / "data" / "processed" / "air_pollution_features.csv"

# Load integrated dataset
df = pd.read_csv(INPUT_PATH)

# Convert date column
df["date"] = pd.to_datetime(df["date"], errors="coerce")

if df["date"].isna().any():
    raise ValueError("Invalid dates found in the master dataset")

# Calendar features
df["year"] = df["date"].dt.year
df["month"] = df["date"].dt.month
df["month_name"] = df["date"].dt.month_name()
df["day"] = df["date"].dt.day
df["day_of_week"] = df["date"].dt.dayofweek
df["day_name"] = df["date"].dt.day_name()
df["day_of_year"] = df["date"].dt.dayofyear
df["quarter"] = df["date"].dt.quarter
df["is_weekend"] = (df["day_of_week"] >= 5).astype(int)

# Cyclical calendar features
df["month_sin"] = np.sin(2 * np.pi * df["month"] / 12)
df["month_cos"] = np.cos(2 * np.pi * df["month"] / 12)

df["day_of_year_sin"] = np.sin(
    2 * np.pi * df["day_of_year"] / 365.25
)

df["day_of_year_cos"] = np.cos(
    2 * np.pi * df["day_of_year"] / 365.25
)

# Weather-derived feature
df["temperature_range_c"] = (
    df["temperature_2m_max"] - df["temperature_2m_min"]
)

# Save engineered dataset
df.to_csv(OUTPUT_PATH, index=False)

print("\nFEATURE ENGINEERING COMPLETED!")

print("\nOriginal dimensions: 78,500 records and 36 columns")
print("New dimensions:", df.shape)

print("\nNew features:")
print([
    "year",
    "month",
    "month_name",
    "day",
    "day_of_week",
    "day_name",
    "day_of_year",
    "quarter",
    "is_weekend",
    "month_sin",
    "month_cos",
    "day_of_year_sin",
    "day_of_year_cos",
    "temperature_range_c"
])

print("\nFirst five records:")
print(df[[
    "date",
    "city",
    "india_aqi_pm",
    "india_aqi_pm_category",
    "year",
    "month_name",
    "day_name",
    "is_weekend",
    "temperature_range_c"
]].head().to_string(index=False))

print("\nSaved file:", OUTPUT_PATH)
