"""Page 1: Executive Overview."""

from __future__ import annotations

import pandas as pd
import plotly.express as px
import streamlit as st

from src.analysis.analytics_service import (
    filter_dataframe,
    get_aqi_category_distribution,
    get_city_rankings,
    get_executive_kpis,
)
from src.rag.knowledge_base import DATASET_LIMITATIONS_SUMMARY
from src.ui.charts import apply_theme, build_aqi_category_bar, build_india_geo_map
from src.ui.styles import render_disclosure_banner, render_kpi_card, render_section_header


def render(df: pd.DataFrame) -> None:
    st.title("Executive Overview")
    render_disclosure_banner(DATASET_LIMITATIONS_SUMMARY)

    # Filters
    all_cities = sorted(df["city"].unique().tolist())
    min_date = df["date"].min().date()
    max_date = df["date"].max().date()

    col_f1, col_f2 = st.columns([2, 1])
    with col_f1:
        selected_cities = st.multiselect(
            "Filter Cities (leave empty for all 50 cities)",
            options=all_cities,
            default=[],
            key="exec_cities",
        )
    with col_f2:
        date_range = st.date_input(
            "Date Range",
            value=(min_date, max_date),
            min_value=min_date,
            max_value=max_date,
            key="exec_dates",
        )

    start_d = date_range[0] if isinstance(date_range, (tuple, list)) and len(date_range) >= 1 else min_date
    end_d = date_range[1] if isinstance(date_range, (tuple, list)) and len(date_range) == 2 else max_date

    filtered = filter_dataframe(df, cities=selected_cities or None, start_date=start_d, end_date=end_d)
    if filtered.empty:
        st.warning("No records match the selected filters.")
        return

    # KPIs
    kpis = get_executive_kpis(filtered)
    k1, k2, k3, k4, k5 = st.columns(5)
    with k1:
        render_kpi_card("Monitored Cities", f"{kpis['total_cities']}", f"{kpis['total_records']:,} records")
    with k2:
        render_kpi_card("Latest Date", kpis["latest_date"], "Daily resolution")
    with k3:
        render_kpi_card("Avg PM-Based AQI", f"{kpis['avg_aqi_pm']:.1f}", f"Overall AQI: {kpis['avg_aqi_overall']:.1f}")
    with k4:
        render_kpi_card("Avg PM2.5", f"{kpis['avg_pm25']:.1f} µg/m³", "Fine particulate")
    with k5:
        render_kpi_card("Avg PM10", f"{kpis['avg_pm10']:.1f} µg/m³", "Coarse particulate")

    # Geo Map & Category Distribution
    city_ranks = get_city_rankings(filtered, metric="india_aqi_pm", ascending=False)
    cat_dist = get_aqi_category_distribution(filtered, column="india_aqi_pm_category")

    c_left, c_right = st.columns([1.25, 1])
    with c_left:
        render_section_header("India Geographical Pollution Map", "City bubble size and color reflect average PM-based AQI.")
        st.plotly_chart(build_india_geo_map(city_ranks), use_container_width=True)
    with c_right:
        render_section_header("AQI Category Distribution", "Share of city-days across India PM-based AQI bands.")
        st.plotly_chart(build_aqi_category_bar(cat_dist), use_container_width=True)

    # Top & Bottom City Comparisons
    render_section_header("Top & Bottom Cities by PM-Based AQI", "Highest vs lowest average PM-based AQI for the selected period.")
    b1, b2 = st.columns(2)
    top10 = city_ranks.head(10).sort_values("avg_aqi_pm", ascending=True)
    bot10 = city_ranks.tail(10).sort_values("avg_aqi_pm", ascending=False)

    with b1:
        fig_top = px.bar(
            top10,
            x="avg_aqi_pm",
            y="city",
            orientation="h",
            color="avg_aqi_pm",
            color_continuous_scale=["#f97316", "#ef4444"],
            title="Top 10 Most Polluted Cities",
            labels={"avg_aqi_pm": "Avg PM-Based AQI", "city": ""},
        )
        fig_top.update_layout(coloraxis_showscale=False)
        st.plotly_chart(apply_theme(fig_top, height=380), use_container_width=True)

    with b2:
        fig_bot = px.bar(
            bot10,
            x="avg_aqi_pm",
            y="city",
            orientation="h",
            color="avg_aqi_pm",
            color_continuous_scale=["#22c55e", "#84cc16"],
            title="Top 10 Cleanest Cities",
            labels={"avg_aqi_pm": "Avg PM-Based AQI", "city": ""},
        )
        fig_bot.update_layout(coloraxis_showscale=False)
        st.plotly_chart(apply_theme(fig_bot, height=380), use_container_width=True)
