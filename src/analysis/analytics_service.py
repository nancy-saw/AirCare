"""Reusable analytics functions shared across dashboard pages and AirCare Assistant."""

from __future__ import annotations

import pandas as pd

from src.utils.config import (
    AQI_CATEGORY_ORDER,
    MONTH_ORDER,
    POLLUTANT_COLUMNS,
    SEASON_ORDER,
    WEATHER_COLUMNS,
)


def filter_dataframe(
    df: pd.DataFrame,
    cities: list[str] | None = None,
    start_date: str | pd.Timestamp | None = None,
    end_date: str | pd.Timestamp | None = None,
) -> pd.DataFrame:
    """Filter dataset by city list and inclusive date range."""
    filtered = df
    if cities:
        filtered = filtered[filtered["city"].isin(cities)]
    if start_date is not None:
        filtered = filtered[filtered["date"] >= pd.to_datetime(start_date)]
    if end_date is not None:
        filtered = filtered[filtered["date"] <= pd.to_datetime(end_date)]
    return filtered


def get_executive_kpis(df: pd.DataFrame) -> dict:
    """Compute top-level KPI metrics from the active DataFrame."""
    if df.empty:
        return {
            "total_cities": 0,
            "latest_date": "N/A",
            "avg_aqi_pm": 0.0,
            "avg_aqi_overall": 0.0,
            "avg_pm25": 0.0,
            "avg_pm10": 0.0,
            "total_records": 0,
        }
    return {
        "total_cities": int(df["city"].nunique()),
        "latest_date": df["date"].max().strftime("%Y-%m-%d"),
        "avg_aqi_pm": round(float(df["india_aqi_pm"].mean()), 2),
        "avg_aqi_overall": round(float(df["india_aqi"].mean()), 2),
        "avg_pm25": round(float(df["pm2_5_mean"].mean()), 2),
        "avg_pm10": round(float(df["pm10_mean"].mean()), 2),
        "total_records": int(len(df)),
    }


def get_aqi_category_distribution(
    df: pd.DataFrame, column: str = "india_aqi_pm_category"
) -> pd.DataFrame:
    """Return ordered AQI category counts and percentages."""
    if df.empty:
        return pd.DataFrame(columns=["category", "count", "percentage"])
    counts = df[column].value_counts()
    rows = []
    total = len(df)
    for cat in AQI_CATEGORY_ORDER:
        cnt = int(counts.get(cat, 0))
        rows.append(
            {
                "category": cat,
                "count": cnt,
                "percentage": round((cnt / total) * 100, 2) if total else 0.0,
            }
        )
    return pd.DataFrame(rows)


def get_city_rankings(
    df: pd.DataFrame, metric: str = "india_aqi_pm", ascending: bool = False
) -> pd.DataFrame:
    """Aggregate city-level pollution, weather, and geographical summary."""
    if df.empty:
        return pd.DataFrame()
    grouped = (
        df.groupby(["city", "state", "region", "latitude", "longitude", "elevation_m"], as_index=False)
        .agg(
            avg_aqi_pm=("india_aqi_pm", "mean"),
            max_aqi_pm=("india_aqi_pm", "max"),
            avg_aqi_overall=("india_aqi", "mean"),
            avg_pm25=("pm2_5_mean", "mean"),
            avg_pm10=("pm10_mean", "mean"),
            avg_no2=("no2_mean", "mean"),
            avg_so2=("so2_mean", "mean"),
            avg_o3=("o3_8h_max", "mean"),
            avg_co=("co_8h_max", "mean"),
            avg_dust=("dust_mean", "mean"),
            avg_temp=("temperature_2m_mean", "mean"),
            avg_humidity=("relative_humidity_2m_mean", "mean"),
            days_count=("date", "count"),
        )
    )
    sort_col = {
        "india_aqi_pm": "avg_aqi_pm",
        "pm2_5_mean": "avg_pm25",
        "pm10_mean": "avg_pm10",
        "no2_mean": "avg_no2",
        "so2_mean": "avg_so2",
        "o3_8h_max": "avg_o3",
        "co_8h_max": "avg_co",
        "dust_mean": "avg_dust",
    }.get(metric, "avg_aqi_pm")
    return grouped.sort_values(sort_col, ascending=ascending).reset_index(drop=True)


def get_city_profile(df: pd.DataFrame, city: str) -> dict:
    """Return detailed statistics for a single city."""
    city_df = df[df["city"] == city]
    if city_df.empty:
        return {"error": f"City '{city}' not found in dataset."}

    first = city_df.iloc[0]
    worst_row = city_df.loc[city_df["india_aqi_pm"].idxmax()]
    best_row = city_df.loc[city_df["india_aqi_pm"].idxmin()]

    return {
        "city": city,
        "state": str(first["state"]),
        "region": str(first["region"]),
        "latitude": float(first["latitude"]),
        "longitude": float(first["longitude"]),
        "elevation_m": float(first["elevation_m"]),
        "records": int(len(city_df)),
        "start_date": city_df["date"].min().strftime("%Y-%m-%d"),
        "end_date": city_df["date"].max().strftime("%Y-%m-%d"),
        "avg_aqi_pm": round(float(city_df["india_aqi_pm"].mean()), 2),
        "median_aqi_pm": round(float(city_df["india_aqi_pm"].median()), 2),
        "max_aqi_pm": int(city_df["india_aqi_pm"].max()),
        "worst_date": worst_row["date"].strftime("%Y-%m-%d"),
        "min_aqi_pm": int(city_df["india_aqi_pm"].min()),
        "best_date": best_row["date"].strftime("%Y-%m-%d"),
        "avg_aqi_overall": round(float(city_df["india_aqi"].mean()), 2),
        "avg_pm25": round(float(city_df["pm2_5_mean"].mean()), 2),
        "avg_pm10": round(float(city_df["pm10_mean"].mean()), 2),
        "avg_no2": round(float(city_df["no2_mean"].mean()), 2),
        "avg_o3": round(float(city_df["o3_8h_max"].mean()), 2),
        "dominant_pm_category": str(city_df["india_aqi_pm_category"].mode().iloc[0]),
    }


def compare_cities(df: pd.DataFrame, cities: list[str]) -> pd.DataFrame:
    """Compare summary metrics across selected cities."""
    sub = df[df["city"].isin(cities)]
    if sub.empty:
        return pd.DataFrame()
    return get_city_rankings(sub, metric="india_aqi_pm", ascending=False)


def get_historical_trends(
    df: pd.DataFrame,
    city: str | None = None,
    start_date: str | pd.Timestamp | None = None,
    end_date: str | pd.Timestamp | None = None,
) -> dict[str, pd.DataFrame]:
    """Compute daily, chronological monthly, yearly, seasonal, and weekday/weekend trends."""
    sub = filter_dataframe(
        df,
        cities=[city] if city else None,
        start_date=start_date,
        end_date=end_date,
    )
    if sub.empty:
        empty = pd.DataFrame()
        return {
            "daily": empty,
            "monthly": empty,
            "yearly": empty,
            "seasonal": empty,
            "weekday_weekend": empty,
        }

    daily = (
        sub.groupby("date", as_index=False)
        .agg(
            india_aqi_pm=("india_aqi_pm", "mean"),
            pm2_5_mean=("pm2_5_mean", "mean"),
            pm10_mean=("pm10_mean", "mean"),
        )
        .sort_values("date")
    )

    monthly = (
        sub.groupby(["month", "month_name"], as_index=False)
        .agg(
            india_aqi_pm=("india_aqi_pm", "mean"),
            pm2_5_mean=("pm2_5_mean", "mean"),
            pm10_mean=("pm10_mean", "mean"),
        )
        .sort_values("month")
    )
    monthly["month_name"] = pd.Categorical(
        monthly["month_name"], categories=MONTH_ORDER, ordered=True
    )
    monthly = monthly.sort_values("month_name")

    yearly = (
        sub.groupby("year", as_index=False)
        .agg(
            india_aqi_pm=("india_aqi_pm", "mean"),
            pm2_5_mean=("pm2_5_mean", "mean"),
            pm10_mean=("pm10_mean", "mean"),
            days=("date", "count"),
        )
        .sort_values("year")
    )

    seasonal = sub.groupby("season", as_index=False).agg(
        india_aqi_pm=("india_aqi_pm", "mean"),
        pm2_5_mean=("pm2_5_mean", "mean"),
        pm10_mean=("pm10_mean", "mean"),
    )
    seasonal["season"] = pd.Categorical(
        seasonal["season"], categories=SEASON_ORDER, ordered=True
    )
    seasonal = seasonal.sort_values("season")

    weekday_weekend = (
        sub.assign(day_type=sub["is_weekend"].map({0: "Weekday", 1: "Weekend"}))
        .groupby("day_type", as_index=False)
        .agg(
            india_aqi_pm=("india_aqi_pm", "mean"),
            pm2_5_mean=("pm2_5_mean", "mean"),
            pm10_mean=("pm10_mean", "mean"),
            no2_mean=("no2_mean", "mean"),
        )
    )

    return {
        "daily": daily,
        "monthly": monthly,
        "yearly": yearly,
        "seasonal": seasonal,
        "weekday_weekend": weekday_weekend,
    }


def get_pollutant_stats(df: pd.DataFrame, city: str | None = None) -> dict:
    """Compute descriptive stats, correlations, and IQR outlier counts for all pollutants."""
    sub = df[df["city"] == city] if city else df
    cols = list(POLLUTANT_COLUMNS.keys())
    if sub.empty:
        return {"summary": pd.DataFrame(), "correlation": pd.DataFrame(), "outliers": pd.DataFrame()}

    summary_rows = []
    outlier_rows = []
    for col in cols:
        series = sub[col].dropna()
        q1 = float(series.quantile(0.25))
        q3 = float(series.quantile(0.75))
        iqr = q3 - q1
        upper_fence = q3 + 1.5 * iqr
        outlier_count = int((series > upper_fence).sum())

        meta = POLLUTANT_COLUMNS[col]
        summary_rows.append(
            {
                "column": col,
                "pollutant": meta["label"],
                "unit": meta["unit"],
                "mean": round(float(series.mean()), 2),
                "median": round(float(series.median()), 2),
                "std": round(float(series.std()), 2),
                "min": round(float(series.min()), 2),
                "p95": round(float(series.quantile(0.95)), 2),
                "max": round(float(series.max()), 2),
            }
        )
        outlier_rows.append(
            {
                "pollutant": meta["label"],
                "q1": round(q1, 2),
                "q3": round(q3, 2),
                "iqr_upper_fence": round(upper_fence, 2),
                "high_outlier_days": outlier_count,
                "outlier_pct": round((outlier_count / len(series)) * 100, 2) if len(series) else 0.0,
            }
        )

    corr_cols = cols + ["india_aqi_pm"]
    corr = sub[corr_cols].corr().round(3)

    return {
        "summary": pd.DataFrame(summary_rows),
        "correlation": corr,
        "outliers": pd.DataFrame(outlier_rows),
    }


def get_weather_correlations(df: pd.DataFrame, city: str | None = None) -> dict:
    """Compute Pearson correlations between weather variables and pollution metrics."""
    sub = df[df["city"] == city] if city else df
    weather_cols = list(WEATHER_COLUMNS.keys())
    target_cols = ["india_aqi_pm", "pm2_5_mean", "pm10_mean", "o3_8h_max"]
    if sub.empty:
        return {"correlation_matrix": pd.DataFrame(), "aqi_correlations": pd.DataFrame()}

    corr_matrix = sub[weather_cols + target_cols].corr().round(3)
    aqi_corr = (
        corr_matrix.loc[weather_cols, ["india_aqi_pm", "pm2_5_mean"]]
        .reset_index()
        .rename(columns={"index": "weather_variable"})
    )
    aqi_corr["label"] = aqi_corr["weather_variable"].map(
        lambda c: WEATHER_COLUMNS[c]["label"]
    )
    return {
        "correlation_matrix": corr_matrix,
        "aqi_correlations": aqi_corr.sort_values("india_aqi_pm", ascending=False),
    }
