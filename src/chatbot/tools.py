"""Grounded Python tool functions for AirCare Assistant."""

from __future__ import annotations

import pandas as pd

from src.analysis.analytics_service import (
    compare_cities,
    get_city_profile,
    get_city_rankings,
    get_historical_trends,
    get_pollutant_stats,
    get_weather_correlations,
)
from src.prediction.predictor import get_model_evaluation_summary, predict_city_horizon
from src.rag.knowledge_base import get_aqi_guide_text


def build_assistant_tools(df: pd.DataFrame) -> list:
    """Create callable Python tool functions bound to the loaded dataset."""
    available_cities = sorted(df["city"].unique().tolist())

    def _resolve_city(name: str) -> str | None:
        lower_map = {c.lower(): c for c in available_cities}
        return lower_map.get(name.strip().lower())

    def get_city_statistics(city: str) -> dict:
        """Get pollution, AQI, weather, and geographical statistics for a monitored Indian city."""
        resolved = _resolve_city(city)
        if not resolved:
            return {"error": f"City '{city}' not found.", "sample_cities": available_cities[:10]}
        return get_city_profile(df, resolved)

    def compare_cities_tool(cities: list[str]) -> dict:
        """Compare air quality and pollutant averages across two or more monitored Indian cities."""
        resolved = []
        missing = []
        for c in cities:
            match = _resolve_city(c)
            if match:
                resolved.append(match)
            else:
                missing.append(c)
        if not resolved:
            return {"error": "None of the requested cities were found.", "missing": missing}
        comp_df = compare_cities(df, resolved)
        records = comp_df.round(2).to_dict(orient="records")
        return {"compared_cities": records, "missing": missing}

    def get_pollution_trends(city: str = "", start_date: str = "", end_date: str = "") -> dict:
        """Get yearly, seasonal, monthly, and weekday vs weekend PM-based AQI trends (optionally for a city)."""
        resolved = _resolve_city(city) if city.strip() else None
        if city.strip() and not resolved:
            return {"error": f"City '{city}' not found."}
        trends = get_historical_trends(
            df,
            city=resolved,
            start_date=start_date or None,
            end_date=end_date or None,
        )
        return {
            "scope": resolved or "All 50 Cities",
            "yearly": trends["yearly"].round(2).to_dict(orient="records"),
            "seasonal": trends["seasonal"].round(2).to_dict(orient="records"),
            "monthly": trends["monthly"].round(2).to_dict(orient="records"),
            "weekday_vs_weekend": trends["weekday_weekend"].round(2).to_dict(orient="records"),
        }

    def get_pollutant_statistics(city: str = "") -> dict:
        """Get mean, median, p95, max, and outlier counts for PM2.5, PM10, NO2, SO2, O3, CO, and Dust."""
        resolved = _resolve_city(city) if city.strip() else None
        if city.strip() and not resolved:
            return {"error": f"City '{city}' not found."}
        stats = get_pollutant_stats(df, city=resolved)
        return {
            "scope": resolved or "All 50 Cities",
            "summary": stats["summary"].to_dict(orient="records"),
            "outliers": stats["outliers"].to_dict(orient="records"),
        }

    def get_weather_pollution_correlations(city: str = "") -> dict:
        """Get Pearson correlations between weather variables (temp, humidity, wind, rain) and AQI/PM2.5."""
        resolved = _resolve_city(city) if city.strip() else None
        if city.strip() and not resolved:
            return {"error": f"City '{city}' not found."}
        res = get_weather_correlations(df, city=resolved)
        return {
            "scope": resolved or "All 50 Cities",
            "correlations": res["aqi_correlations"].to_dict(orient="records"),
            "note": "Correlation indicates statistical association, not causation.",
        }

    def get_top_or_bottom_cities(top_n: int = 5, cleanest: bool = False) -> dict:
        """Get the most polluted (cleanest=False) or cleanest (cleanest=True) cities by average PM-based AQI."""
        rankings = get_city_rankings(df, metric="india_aqi_pm", ascending=cleanest)
        subset = rankings.head(max(1, min(int(top_n), 20)))
        return {
            "order": "cleanest_first" if cleanest else "most_polluted_first",
            "cities": subset[["city", "state", "region", "avg_aqi_pm", "avg_pm25", "avg_pm10"]]
            .round(2)
            .to_dict(orient="records"),
        }

    def get_model_prediction_and_metrics(
        city: str,
        target: str = "india_aqi_pm",
        horizon_days: int = 1,
        model_name: str = "random_forest",
    ) -> dict:
        """Forecast PM-based AQI (india_aqi_pm) or PM2.5 (pm2_5_mean) for a city and return test evaluation metrics."""
        resolved = _resolve_city(city)
        if not resolved:
            return {"error": f"City '{city}' not found."}
        target_col = target if target in ("india_aqi_pm", "pm2_5_mean") else "india_aqi_pm"
        horizon = horizon_days if horizon_days in (1, 3, 7) else 1
        model = model_name if model_name in ("random_forest", "gradient_boosting") else "random_forest"

        forecast = predict_city_horizon(
            df, city=resolved, target_col=target_col, model_name=model, horizon_days=horizon
        )
        eval_summary = get_model_evaluation_summary(target_col)
        return {
            "forecast": forecast,
            "test_metrics": eval_summary["models"],
        }

    def explain_aqi_and_health(category: str = "") -> dict:
        """Explain India AQI categories, health impacts, public-health advisories, and dataset limitations."""
        return get_aqi_guide_text(category or None)

    return [
        get_city_statistics,
        compare_cities_tool,
        get_pollution_trends,
        get_pollutant_statistics,
        get_weather_pollution_correlations,
        get_top_or_bottom_cities,
        get_model_prediction_and_metrics,
        explain_aqi_and_health,
    ]
