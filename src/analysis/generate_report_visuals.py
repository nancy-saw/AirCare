"""Generate dark-themed analytical report figures for README.md."""

from __future__ import annotations

from pathlib import Path
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns

from src.analysis.analytics_service import (
    get_aqi_category_distribution,
    get_city_rankings,
    get_historical_trends,
)
from src.data.loader import load_features_data
from src.prediction.predictor import get_model_evaluation_summary, get_test_predictions
from src.utils.config import AQI_CATEGORY_ORDER, DOCS_DIR

IMAGES_DIR = DOCS_DIR / "images"

BG_DARK = "#0b1120"
CARD_DARK = "#111827"
TEXT_LIGHT = "#f1f5f9"
TEXT_MUTED = "#94a3b8"
GRID_COLOR = "#1e293b"
ACCENT_CYAN = "#06b6d4"
ACCENT_BLUE = "#3b82f6"
ACCENT_GREEN = "#22c55e"
ACCENT_ORANGE = "#f97316"
ACCENT_RED = "#ef4444"


def _style_ax(ax: plt.Axes) -> None:
    ax.set_facecolor(CARD_DARK)
    ax.tick_params(colors=TEXT_MUTED, labelsize=9)
    ax.xaxis.label.set_color(TEXT_LIGHT)
    ax.yaxis.label.set_color(TEXT_LIGHT)
    ax.title.set_color(TEXT_LIGHT)
    ax.grid(color=GRID_COLOR, linestyle="--", linewidth=0.6, alpha=0.8)
    for spine in ax.spines.values():
        spine.set_color(GRID_COLOR)


def generate_all(output_dir: Path = IMAGES_DIR) -> list[Path]:
    output_dir.mkdir(parents=True, exist_ok=True)
    df = load_features_data()
    saved: list[Path] = []

    plt.rcParams.update({"figure.facecolor": BG_DARK, "savefig.facecolor": BG_DARK})

    # 1. Top 10 Most Polluted vs Top 10 Cleanest Cities
    ranks = get_city_rankings(df, metric="india_aqi_pm", ascending=False)
    top10 = ranks.head(10).sort_values("avg_aqi_pm", ascending=True)
    bot10 = ranks.tail(10).sort_values("avg_aqi_pm", ascending=True)

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13, 5.2), dpi=160)
    _style_ax(ax1)
    _style_ax(ax2)

    ax1.barh(top10["city"], top10["avg_aqi_pm"], color=ACCENT_RED, alpha=0.88)
    ax1.set_title("Top 10 Most Polluted Cities (Avg PM-Based AQI)", fontweight="bold", pad=10)
    ax1.set_xlabel("Average india_aqi_pm")
    for idx, val in enumerate(top10["avg_aqi_pm"]):
        ax1.text(val + 2, idx, f"{val:.1f}", va="center", color=TEXT_LIGHT, fontsize=8.5)
    ax1.set_xlim(0, top10["avg_aqi_pm"].max() * 1.15)

    ax2.barh(bot10["city"], bot10["avg_aqi_pm"], color=ACCENT_GREEN, alpha=0.88)
    ax2.set_title("Top 10 Cleanest Cities (Avg PM-Based AQI)", fontweight="bold", pad=10)
    ax2.set_xlabel("Average india_aqi_pm")
    for idx, val in enumerate(bot10["avg_aqi_pm"]):
        ax2.text(val + 0.8, idx, f"{val:.1f}", va="center", color=TEXT_LIGHT, fontsize=8.5)
    ax2.set_xlim(0, bot10["avg_aqi_pm"].max() * 1.2)

    fig.tight_layout(pad=2.0)
    p1 = output_dir / "top_bottom_cities_aqi.png"
    fig.savefig(p1, bbox_inches="tight")
    plt.close(fig)
    saved.append(p1)

    # 2. Monthly (Chronological) & Yearly Trends
    trends = get_historical_trends(df)
    monthly = trends["monthly"]
    yearly = trends["yearly"]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13, 4.8), dpi=160)
    _style_ax(ax1)
    _style_ax(ax2)

    short_months = [m[:3] for m in monthly["month_name"].astype(str)]
    ax1.plot(short_months, monthly["india_aqi_pm"], marker="o", color=ACCENT_CYAN, linewidth=2.4)
    ax1.fill_between(short_months, monthly["india_aqi_pm"], color=ACCENT_CYAN, alpha=0.15)
    ax1.set_title("Chronological Monthly Avg PM-Based AQI (All 50 Cities)", fontweight="bold", pad=10)
    ax1.set_ylabel("Avg india_aqi_pm")

    ax2.bar(yearly["year"].astype(str), yearly["india_aqi_pm"], color=ACCENT_BLUE, width=0.55, alpha=0.9)
    ax2.set_title("Year-over-Year Avg PM-Based AQI", fontweight="bold", pad=10)
    ax2.set_ylabel("Avg india_aqi_pm")
    for idx, val in enumerate(yearly["india_aqi_pm"]):
        ax2.text(idx, val + 1.5, f"{val:.1f}", ha="center", color=TEXT_LIGHT, fontsize=9)
    ax2.set_ylim(0, yearly["india_aqi_pm"].max() * 1.18)

    fig.tight_layout(pad=2.0)
    p2 = output_dir / "monthly_seasonal_trends.png"
    fig.savefig(p2, bbox_inches="tight")
    plt.close(fig)
    saved.append(p2)

    # 3. Pollutant & Weather Correlation Heatmap
    corr_cols = [
        "india_aqi_pm",
        "pm2_5_mean",
        "pm10_mean",
        "no2_mean",
        "so2_mean",
        "o3_8h_max",
        "co_8h_max",
        "temperature_2m_mean",
        "relative_humidity_2m_mean",
        "wind_speed_10m_max",
        "precipitation_sum",
    ]
    labels = [
        "PM AQI",
        "PM2.5",
        "PM10",
        "NO2",
        "SO2",
        "O3 (8h)",
        "CO (8h)",
        "Temp",
        "Humidity",
        "Wind Max",
        "Precip",
    ]
    corr_mat = df[corr_cols].corr()
    corr_mat.index = labels
    corr_mat.columns = labels

    fig, ax = plt.subplots(figsize=(10, 7.2), dpi=160)
    ax.set_facecolor(CARD_DARK)
    sns.heatmap(
        corr_mat,
        annot=True,
        fmt=".2f",
        cmap="RdBu_r",
        vmin=-1,
        vmax=1,
        center=0,
        square=True,
        linewidths=0.5,
        linecolor=BG_DARK,
        cbar_kws={"shrink": 0.8},
        ax=ax,
    )
    ax.set_title("Pollutant & Weather Correlation Matrix (All 79,250 City-Days)", color=TEXT_LIGHT, fontweight="bold", pad=12)
    ax.tick_params(colors=TEXT_LIGHT, labelsize=9)

    fig.tight_layout()
    p3 = output_dir / "pollutant_weather_correlation.png"
    fig.savefig(p3, bbox_inches="tight")
    plt.close(fig)
    saved.append(p3)

    # 4. AQI Category Comparison: india_aqi_pm vs india_aqi
    pm_dist = get_aqi_category_distribution(df, "india_aqi_pm_category")
    overall_dist = get_aqi_category_distribution(df, "india_aqi_category")

    fig, ax = plt.subplots(figsize=(10.5, 4.8), dpi=160)
    _style_ax(ax)
    x = np.arange(len(AQI_CATEGORY_ORDER))
    width = 0.38
    ax.bar(x - width / 2, pm_dist["percentage"], width, label="PM-Based AQI (india_aqi_pm)", color=ACCENT_CYAN)
    ax.bar(x + width / 2, overall_dist["percentage"], width, label="Overall AQI (india_aqi, O3-dominated)", color=ACCENT_ORANGE)
    ax.set_xticks(x)
    ax.set_xticklabels(AQI_CATEGORY_ORDER)
    ax.set_ylabel("Share of City-Days (%)")
    ax.set_title("PM-Based AQI vs Overall India AQI Category Distribution", fontweight="bold", pad=10)
    ax.legend(facecolor=CARD_DARK, edgecolor=GRID_COLOR, labelcolor=TEXT_LIGHT)

    fig.tight_layout()
    p4 = output_dir / "aqi_category_comparison.png"
    fig.savefig(p4, bbox_inches="tight")
    plt.close(fig)
    saved.append(p4)

    # 5. ML Evaluation & Delhi Test-Period Actual vs Predicted
    eval_summary = get_model_evaluation_summary("india_aqi_pm")
    delhi_preds = get_test_predictions("india_aqi_pm", city="Delhi").tail(120)

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13, 4.8), dpi=160)
    _style_ax(ax1)
    _style_ax(ax2)

    model_names = ["Persistence\nBaseline", "Random\nForest", "Gradient\nBoosting"]
    model_keys = ["persistence_baseline", "random_forest", "gradient_boosting"]
    maes = [eval_summary["models"][k]["test"]["mae"] for k in model_keys]
    rmses = [eval_summary["models"][k]["test"]["rmse"] for k in model_keys]

    x_m = np.arange(len(model_names))
    w_m = 0.35
    ax1.bar(x_m - w_m / 2, maes, w_m, label="Test MAE", color=ACCENT_CYAN)
    ax1.bar(x_m + w_m / 2, rmses, w_m, label="Test RMSE", color=ACCENT_BLUE)
    ax1.set_xticks(x_m)
    ax1.set_xticklabels(model_names)
    ax1.set_ylabel("Error (AQI points)")
    ax1.set_title("Test-Period Forecasting Error (india_aqi_pm)", fontweight="bold", pad=10)
    ax1.legend(facecolor=CARD_DARK, edgecolor=GRID_COLOR, labelcolor=TEXT_LIGHT)

    ax2.plot(delhi_preds["date"], delhi_preds["actual"], label="Actual", color=TEXT_MUTED, linewidth=1.5)
    ax2.plot(delhi_preds["date"], delhi_preds["random_forest"], label="Random Forest", color=ACCENT_GREEN, linewidth=1.6)
    ax2.set_title("Delhi Test Period: Actual vs Random Forest (Last 120 Days)", fontweight="bold", pad=10)
    ax2.set_ylabel("PM-Based AQI")
    ax2.tick_params(axis="x", rotation=25)
    ax2.legend(facecolor=CARD_DARK, edgecolor=GRID_COLOR, labelcolor=TEXT_LIGHT)

    fig.tight_layout(pad=2.0)
    p5 = output_dir / "model_evaluation_actual_vs_pred.png"
    fig.savefig(p5, bbox_inches="tight")
    plt.close(fig)
    saved.append(p5)

    return saved


if __name__ == "__main__":
    paths = generate_all()
    for p in paths:
        print(f"Generated: {p}")
