
import pandas as pd
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]
RAW_PATH = PROJECT_ROOT / "data" / "raw"

weather = pd.read_csv(RAW_PATH / "weather_daily.csv")
air = pd.read_csv(RAW_PATH / "air_quality_daily.csv")
cities = pd.read_csv(RAW_PATH / "cities.csv")

# Convert dates for analysis
weather["date"] = pd.to_datetime(weather["date"], errors="coerce")
air["date"] = pd.to_datetime(air["date"], errors="coerce")

# 1. Date ranges
print("\n1. DATE RANGES")
for name, df in [("Weather", weather), ("Air Quality", air)]:
    print(f"\n{name}")
    print("Start:", df["date"].min())
    print("End:", df["date"].max())
    print("Invalid dates:", df["date"].isna().sum())

# 2. City coverage
print("\n2. CITY COVERAGE")
for name, df in [("Weather", weather), ("Air Quality", air)]:
    print(f"\n{name}")
    print("Unique cities:", df["city"].nunique())
    print("Cities missing from city reference:",
          sorted(set(df["city"]) - set(cities["city"])))

# 3. City-date duplicate checks
print("\n3. CITY-DATE DUPLICATES")
print("Weather:", weather.duplicated(["city", "date"]).sum())
print("Air Quality:", air.duplicated(["city", "date"]).sum())

# 4. Weather consistency checks
print("\n4. WEATHER CONSISTENCY")
print("Max temperature below min:",
      (weather["temperature_2m_max"] <
       weather["temperature_2m_min"]).sum())

print("Mean temperature outside min/max:",
      ((weather["temperature_2m_mean"] <
        weather["temperature_2m_min"]) |
       (weather["temperature_2m_mean"] >
        weather["temperature_2m_max"])).sum())

print("Negative precipitation:",
      (weather["precipitation_sum"] < 0).sum())

print("Humidity outside 0-100:",
      ((weather["relative_humidity_2m_mean"] < 0) |
       (weather["relative_humidity_2m_mean"] > 100)).sum())

# 5. Air quality consistency checks
print("\n5. AIR QUALITY CONSISTENCY")

for column in [
    "pm2_5_mean", "pm2_5_max",
    "pm10_mean", "pm10_max",
    "no2_mean", "so2_mean",
    "o3_8h_max", "co_8h_max",
    "dust_mean", "aod_mean"
]:
    print(f"Negative {column}: {(air[column] < 0).sum()}")

print("PM2.5 max below mean:",
      (air["pm2_5_max"] < air["pm2_5_mean"]).sum())

print("PM10 max below mean:",
      (air["pm10_max"] < air["pm10_mean"]).sum())

print("Hours available outside 0-24:",
      ((air["hours_available"] < 0) |
       (air["hours_available"] > 24)).sum())

# 6. AQI categories
print("\n6. INDIA AQI CATEGORY COUNTS")
print(air["india_aqi_category"].value_counts())

print("\n7. INDIA AQI PM CATEGORY COUNTS")
print(air["india_aqi_pm_category"].value_counts())

# 7. Weather and air-quality date coverage
print("\n8. DATE COVERAGE COMPARISON")
weather_keys = set(zip(weather["city"], weather["date"]))
air_keys = set(zip(air["city"], air["date"]))

print("Matching city-date records:", len(weather_keys & air_keys))
print("Weather records without air-quality match:",
      len(weather_keys - air_keys))
print("Air-quality records without weather match:",
      len(air_keys - weather_keys))

print("\nDEEPER QUALITY CHECKS COMPLETED!")
