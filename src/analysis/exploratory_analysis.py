
import pandas as pd
from pathlib import Path

# Project paths
PROJECT_ROOT = Path(__file__).resolve().parents[2]

INPUT_PATH = PROJECT_ROOT / "data" / "processed" / "air_pollution_features.csv"

# Load dataset
df = pd.read_csv(INPUT_PATH)

# Convert date column
df["date"] = pd.to_datetime(df["date"])

print("\n========== DATASET OVERVIEW ==========")

print("Dataset shape:", df.shape)
print("\nDate range:")
print("Start:", df["date"].min())
print("End:", df["date"].max())

print("\nNumber of cities:", df["city"].nunique())

# 1. City-wise average AQI
print("\n========== CITY-WISE AQI RANKING ==========")

city_aqi = (
    df.groupby("city")["india_aqi_pm"]
    .mean()
    .sort_values(ascending=False)
)

print(city_aqi.head(10))

# 2. Monthly average AQI
print("\n========== MONTHLY AQI ==========")

monthly_aqi = (
    df.groupby("month_name")["india_aqi_pm"]
    .mean()
)

print(monthly_aqi)

# 3. Year-wise average AQI
print("\n========== YEAR-WISE AQI ==========")

yearly_aqi = (
    df.groupby("year")["india_aqi_pm"]
    .mean()
)

print(yearly_aqi)

# 4. Pollutant averages
print("\n========== POLLUTANT AVERAGES ==========")

pollutants = [
    "pm2_5_mean",
    "pm10_mean",
    "no2_mean",
    "so2_mean",
    "o3_8h_max",
    "co_8h_max",
    "dust_mean"
]

print(df[pollutants].mean().sort_values(ascending=False))

# 5. Weather and AQI relationship
print("\n========== WEATHER CORRELATION ==========")

weather_columns = [
    "temperature_2m_mean",
    "relative_humidity_2m_mean",
    "wind_speed_10m_max",
    "precipitation_sum",
    "india_aqi_pm"
]

print(df[weather_columns].corr()["india_aqi_pm"].sort_values(ascending=False))

print("\nEDA summary completed successfully!")
