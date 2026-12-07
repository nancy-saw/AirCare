
import pandas as pd
from pathlib import Path

# Project paths
PROJECT_ROOT = Path(__file__).resolve().parents[2]

RAW_PATH = PROJECT_ROOT / "data" / "raw"
PROCESSED_PATH = PROJECT_ROOT / "data" / "processed"

PROCESSED_PATH.mkdir(parents=True, exist_ok=True)

# Load original datasets
air = pd.read_csv(RAW_PATH / "air_quality_daily.csv")
weather = pd.read_csv(RAW_PATH / "weather_daily.csv")
cities = pd.read_csv(RAW_PATH / "cities.csv")

# Convert dates
air["date"] = pd.to_datetime(air["date"], errors="coerce")
weather["date"] = pd.to_datetime(weather["date"], errors="coerce")

# Check date conversion
assert air["date"].notna().all(), "Invalid air-quality dates found"
assert weather["date"].notna().all(), "Invalid weather dates found"

print("AIR QUALITY DATE RANGE:")
print(air["date"].min(), "to", air["date"].max())

print("\nWEATHER DATE RANGE:")
print(weather["date"].min(), "to", weather["date"].max())

# Merge air quality with weather
merged = pd.merge(
    air,
    weather,
    on=["city", "date"],
    how="left",
    validate="one_to_one",
    indicator=True
)

# Verify matching records
print("\nMERGE MATCHING RESULTS:")
print(merged["_merge"].value_counts())

assert (merged["_merge"] == "both").all(), \
    "Some air-quality records did not match weather records"

merged = merged.drop(columns=["_merge"])

# Add city information
merged = pd.merge(
    merged,
    cities,
    on="city",
    how="left",
    validate="many_to_one",
    indicator=True
)

print("\nCITY MATCHING RESULTS:")
print(merged["_merge"].value_counts())

assert (merged["_merge"] == "both").all(), \
    "Some records did not match city information"

merged = merged.drop(columns=["_merge"])

# Save integrated dataset
output_file = PROCESSED_PATH / "air_pollution_master.csv"

merged.to_csv(output_file, index=False)

print("\nINTEGRATION COMPLETED!")
print("Final dimensions:", merged.shape)
print("Total columns:", len(merged.columns))
print("Saved file:", output_file)
print("\nFirst five records:")
print(merged.head().to_string())
