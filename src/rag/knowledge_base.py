"""Curated domain knowledge base for India AQI categories, health guidance, and dataset caveats."""

from __future__ import annotations

AQI_CATEGORIES_GUIDE = [
    {
        "category": "Good",
        "range": "0-50",
        "health_impact": "Minimal impact.",
        "advisory": "Air quality is satisfactory; normal outdoor activities are safe for all groups.",
    },
    {
        "category": "Satisfactory",
        "range": "51-100",
        "health_impact": "Minor breathing discomfort to sensitive people.",
        "advisory": "Unusually sensitive individuals may consider limiting prolonged outdoor exertion.",
    },
    {
        "category": "Moderate",
        "range": "101-200",
        "health_impact": "Breathing discomfort to people with lung/heart disease, children, and older adults.",
        "advisory": "Sensitive groups should reduce prolonged or heavy outdoor exertion.",
    },
    {
        "category": "Poor",
        "range": "201-300",
        "health_impact": "Breathing discomfort to most people on prolonged exposure.",
        "advisory": "Avoid prolonged outdoor exertion; sensitive groups should stay indoors when possible.",
    },
    {
        "category": "Very Poor",
        "range": "301-400",
        "health_impact": "Respiratory illness on prolonged exposure; pronounced effect on heart/lung patients.",
        "advisory": "Avoid outdoor physical activity; keep windows closed and consider air filtration/masks.",
    },
    {
        "category": "Severe",
        "range": "401-500",
        "health_impact": "Affects healthy people and seriously impacts those with existing diseases.",
        "advisory": "Stay indoors, avoid all outdoor exertion, and follow local public-health advisories.",
    },
]

DATASET_LIMITATIONS_SUMMARY = (
    "Data Source & Caveats: This platform uses modelled daily weather and air-quality data "
    "(AkshayKarthick/india-weather-air-quality, derived from CAMS/Open-Meteo), NOT direct CPCB "
    "ground-station observations. Because CAMS modelled ozone (O3) can dominate the overall "
    "`india_aqi` calculation, this platform uses PM-based AQI (`india_aqi_pm`) as its primary "
    "metric while retaining `india_aqi` for comparison."
)


def get_aqi_guide_text(category: str | None = None) -> dict:
    """Return India AQI category definitions, health impacts, and public-health advisories."""
    if category:
        match = [c for c in AQI_CATEGORIES_GUIDE if c["category"].lower() == category.strip().lower()]
        if match:
            return {"category": match[0], "limitations": DATASET_LIMITATIONS_SUMMARY}
    return {"categories": AQI_CATEGORIES_GUIDE, "limitations": DATASET_LIMITATIONS_SUMMARY}
