"""Page 4: Pollutant Analysis."""

from __future__ import annotations

import pandas as pd
import plotly.express as px
import streamlit as st

from src.analysis.analytics_service import get_city_rankings, get_pollutant_stats
from src.ui.charts import apply_theme
from src.ui.styles import render_disclosure_banner, render_section_header
from src.utils.config import POLLUTANT_COLUMNS


def render(df: pd.DataFrame) -> None:
    st.title("Pollutant Analysis")
    render_disclosure_banner(
        "Analyzes PM2.5, PM10, NO2, SO2, O3 (8h max), CO (8h max), and Dust. "
        "Note: Statistical correlations highlight co-movement and do NOT prove causation."
    )

    all_cities = ["All Cities"] + sorted(df["city"].unique().tolist())
    col1, col2 = st.columns(2)
    with col1:
        city_choice = st.selectbox("City Scope", options=all_cities, key="poll_city")
    with col2:
        pollutant_col = st.selectbox(
            "Focus Pollutant",
            options=list(POLLUTANT_COLUMNS.keys()),
            format_func=lambda c: f"{POLLUTANT_COLUMNS[c]['label']} ({POLLUTANT_COLUMNS[c]['unit']})",
            key="poll_focus",
        )

    city_filter = None if city_choice == "All Cities" else city_choice
    sub = df[df["city"] == city_filter] if city_filter else df
    stats = get_pollutant_stats(df, city=city_filter)

    render_section_header("Statistical Summary", f"Scope: {city_choice}")
    st.dataframe(stats["summary"], use_container_width=True, hide_index=True)

    c_left, c_right = st.columns(2)
    with c_left:
        sample_sub = sub.sample(min(len(sub), 8000), random_state=42)
        label = POLLUTANT_COLUMNS[pollutant_col]["label"]
        fig_hist = px.histogram(
            sample_sub,
            x=pollutant_col,
            nbins=50,
            title=f"{label} Distribution",
            labels={pollutant_col: f"{label} ({POLLUTANT_COLUMNS[pollutant_col]['unit']})"},
        )
        fig_hist.update_traces(marker_color="#06b6d4")
        st.plotly_chart(apply_theme(fig_hist, height=370), use_container_width=True)

    with c_right:
        fig_corr = px.imshow(
            stats["correlation"],
            text_auto=True,
            color_continuous_scale="RdBu_r",
            zmin=-1,
            zmax=1,
            title="Pollutant & PM-Based AQI Correlation Matrix",
        )
        st.plotly_chart(apply_theme(fig_corr, height=370), use_container_width=True)

    render_section_header("City-Wise Pollutant Ranking", f"Top 15 cities by average {POLLUTANT_COLUMNS[pollutant_col]['label']}.")
    city_ranks = get_city_rankings(df, metric=pollutant_col, ascending=False).head(15)
    metric_map = {
        "pm2_5_mean": "avg_pm25",
        "pm10_mean": "avg_pm10",
        "no2_mean": "avg_no2",
        "so2_mean": "avg_so2",
        "o3_8h_max": "avg_o3",
        "co_8h_max": "avg_co",
        "dust_mean": "avg_dust",
    }
    rank_col = metric_map.get(pollutant_col, "avg_pm25")
    fig_rank = px.bar(
        city_ranks.sort_values(rank_col, ascending=True),
        x=rank_col,
        y="city",
        orientation="h",
        color=rank_col,
        color_continuous_scale=["#3b82f6", "#06b6d4", "#f97316"],
        title=f"Top 15 Cities by {POLLUTANT_COLUMNS[pollutant_col]['label']}",
        labels={rank_col: POLLUTANT_COLUMNS[pollutant_col]["unit"], "city": ""},
    )
    fig_rank.update_layout(coloraxis_showscale=False)
    st.plotly_chart(apply_theme(fig_rank, height=420), use_container_width=True)

    render_section_header("Outlier Investigation (IQR Upper Fence)", "Extreme high-pollution days are retained and documented, never silently deleted.")
    st.dataframe(stats["outliers"], use_container_width=True, hide_index=True)
