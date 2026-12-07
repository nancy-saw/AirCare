"""Centralized configuration, paths, constants, and environment helpers."""

from __future__ import annotations

import os
from pathlib import Path
from dotenv import load_dotenv

PROJECT_ROOT = Path(__file__).resolve().parents[2]

# Load environment variables from .env if present
load_dotenv(PROJECT_ROOT / ".env")

DATA_RAW_DIR = PROJECT_ROOT / "data" / "raw"
DATA_PROCESSED_DIR = PROJECT_ROOT / "data" / "processed"
ARTIFACTS_DIR = PROJECT_ROOT / "artifacts"
MODELS_DIR = ARTIFACTS_DIR / "models"
EVALUATION_DIR = ARTIFACTS_DIR / "evaluation"
DOCS_DIR = PROJECT_ROOT / "docs"

FEATURES_CSV_PATH = DATA_PROCESSED_DIR / "air_pollution_features.csv"
MASTER_CSV_PATH = DATA_PROCESSED_DIR / "air_pollution_master.csv"
CITIES_CSV_PATH = DATA_RAW_DIR / "cities.csv"

MONTH_ORDER = [
    "January", "February", "March", "April", "May", "June",
    "July", "August", "September", "October", "November", "December",
]

WEEKDAY_ORDER = [
    "Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday", "Sunday",
]

AQI_CATEGORY_ORDER = [
    "Good", "Satisfactory", "Moderate", "Poor", "Very Poor", "Severe",
]

AQI_CATEGORY_COLORS = {
    "Good": "#22c55e",
    "Satisfactory": "#84cc16",
    "Moderate": "#eab308",
    "Poor": "#f97316",
    "Very Poor": "#ef4444",
    "Severe": "#991b1b",
}

POLLUTANT_COLUMNS = {
    "pm2_5_mean": {"label": "PM2.5", "unit": "µg/m³"},
    "pm10_mean": {"label": "PM10", "unit": "µg/m³"},
    "no2_mean": {"label": "NO2", "unit": "µg/m³"},
    "so2_mean": {"label": "SO2", "unit": "µg/m³"},
    "o3_8h_max": {"label": "O3 (8h max)", "unit": "µg/m³"},
    "co_8h_max": {"label": "CO (8h max)", "unit": "µg/m³"},
    "dust_mean": {"label": "Dust", "unit": "µg/m³"},
}

WEATHER_COLUMNS = {
    "temperature_2m_mean": {"label": "Mean Temperature", "unit": "°C"},
    "temperature_range_c": {"label": "Diurnal Temp Range", "unit": "°C"},
    "relative_humidity_2m_mean": {"label": "Relative Humidity", "unit": "%"},
    "wind_speed_10m_max": {"label": "Max Wind Speed", "unit": "km/h"},
    "precipitation_sum": {"label": "Precipitation", "unit": "mm"},
}

SEASON_MAP = {
    12: "Winter (DJF)",
    1: "Winter (DJF)",
    2: "Winter (DJF)",
    3: "Summer / Pre-Monsoon (MAM)",
    4: "Summer / Pre-Monsoon (MAM)",
    5: "Summer / Pre-Monsoon (MAM)",
    6: "Monsoon (JJAS)",
    7: "Monsoon (JJAS)",
    8: "Monsoon (JJAS)",
    9: "Monsoon (JJAS)",
    10: "Post-Monsoon (ON)",
    11: "Post-Monsoon (ON)",
}

SEASON_ORDER = [
    "Winter (DJF)",
    "Summer / Pre-Monsoon (MAM)",
    "Monsoon (JJAS)",
    "Post-Monsoon (ON)",
]


def get_gemini_api_key() -> str | None:
    """Return the configured Gemini API key from environment variables, if any."""
    key = os.getenv("GEMINI_API_KEY", "").strip()
    if not key or key == "your_gemini_api_key_here":
        return None
    return key


def get_gemini_model() -> str:
    """Return the configured Gemini model name."""
    return os.getenv("GEMINI_MODEL", "gemini-3.5-flash-lite").strip() or "gemini-3.5-flash-lite"
