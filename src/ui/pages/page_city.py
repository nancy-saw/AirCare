"""Page 2: City Intelligence."""

from __future__ import annotations

import pandas as pd
import plotly.express as px
import streamlit as st

from src.analysis.analytics_service import (
    compare_cities,
    get_aqi_category_distribution,
    get_city_profile,
    get_city_rankings,
)
from src.ui.charts import apply_theme, build_aqi_category_bar, build_india_geo_map
from src.ui.styles import render_kpi_card, render_section_header


def render(df: pd.DataFrame) -> None:
    st.title("City Intelligence")
    st.caption("Deep-dive into individual city profiles, state/regional context, and multi-city comparisons.")

    all_cities = sorted(df["city"].unique().tolist())
    rankings = get_city_rankings(df, metric="india_aqi_pm", ascending=False)
    rankings["rank"] = range(1, len(rankings) + 1)

    c1, c2 = st.columns([1, 2])
    with c1:
        default_idx = all_cities.index("Delhi") if "Delhi" in all_cities else 0
        selected_city = st.selectbox("Select Primary City", options=all_cities, index=default_idx, key="city_primary")
    with c2:
        default_cmp = [c for c in ["Delhi", "Mumbai", "Bengaluru", "Agra"] if c in all_cities]
        compare_list = st.multiselect(
            "Compare Multiple Cities",
            options=all_cities,
            default=default_cmp[:3],
            key="city_compare",
        )

    profile = get_city_profile(df, selected_city)
    city_rank_row = rankings[rankings["city"] == selected_city].iloc[0]

    render_section_header(
        f"{selected_city} — City Profile",
        f"State: {profile['state']} | Region: {profile['region']} | Elevation: {profile['elevation_m']:.0f} m | Rank: #{int(city_rank_row['rank'])} of {len(rankings)}",
    )

    k1, k2, k3, k4, k5 = st.columns(5)
    with k1:
        render_kpi_card("Avg PM AQI", f"{profile['avg_aqi_pm']:.1f}", f"Median: {profile['median_aqi_pm']:.1f}")
    with k2:
        render_kpi_card("Peak PM AQI", f"{profile['max_aqi_pm']}", f"On {profile['worst_date']}")
    with k3:
        render_kpi_card("Avg PM2.5", f"{profile['avg_pm25']:.1f} µg/m³")
    with k4:
        render_kpi_card("Avg PM10", f"{profile['avg_pm10']:.1f} µg/m³")
    with k5:
        render_kpi_card("Dominant Band", profile["dominant_pm_category"], f"Overall AQI: {profile['avg_aqi_overall']:.1f}")

    city_df = df[df["city"] == selected_city].sort_values("date")
    cat_dist = get_aqi_category_distribution(city_df)

    col_a, col_b = st.columns([1.4, 1])
    with col_a:
        fig_hist = px.line(
            city_df,
            x="date",
            y="india_aqi_pm",
            title=f"{selected_city}: Daily PM-Based AQI Trend",
            labels={"date": "Date", "india_aqi_pm": "PM-Based AQI"},
        )
        fig_hist.update_traces(line_color="#06b6d4", line_width=1.4)
        st.plotly_chart(apply_theme(fig_hist, height=370), use_container_width=True)
    with col_b:
        st.plotly_chart(build_aqi_category_bar(cat_dist, f"{selected_city}: AQI Category Share"), use_container_width=True)

    # Multi-city comparison
    if compare_list:
        render_section_header("Multi-City Comparison", "Comparing average PM-based AQI, PM2.5, PM10, and historical trajectories.")
        comp_df = compare_cities(df, compare_list)
        m1, m2 = st.columns([1.15, 1])
        with m1:
            sub_ts = df[df["city"].isin(compare_list)].copy()
            sub_monthly = (
                sub_ts.assign(year_month=sub_ts["date"].dt.to_period("M").astype(str))
                .groupby(["year_month", "city"], as_index=False)["india_aqi_pm"]
                .mean()
            )
            fig_cmp = px.line(
                sub_monthly,
                x="year_month",
                y="india_aqi_pm",
                color="city",
                title="Monthly Average PM-Based AQI Comparison",
                labels={"year_month": "Month", "india_aqi_pm": "Avg PM-Based AQI"},
            )
            st.plotly_chart(apply_theme(fig_cmp, height=390), use_container_width=True)
        with m2:
            st.plotly_chart(
                build_india_geo_map(comp_df, title="Selected Cities Geographical Comparison"),
                use_container_width=True,
            )

        st.dataframe(
            comp_df[["city", "state", "region", "avg_aqi_pm", "avg_pm25", "avg_pm10", "avg_no2", "avg_o3", "avg_temp", "avg_humidity"]]
            .round(2),
            use_container_width=True,
            hide_index=True,
        )

    with st.expander("Full City Ranking Table (All 50 Cities)"):
        st.dataframe(
            rankings[["rank", "city", "state", "region", "avg_aqi_pm", "max_aqi_pm", "avg_pm25", "avg_pm10", "avg_aqi_overall"]]
            .round(2),
            use_container_width=True,
            hide_index=True,
        )
