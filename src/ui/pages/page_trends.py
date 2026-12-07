"""Page 3: Historical Trends."""

from __future__ import annotations

import pandas as pd
import plotly.express as px
import streamlit as st

from src.analysis.analytics_service import get_historical_trends
from src.ui.charts import apply_theme
from src.ui.styles import render_section_header


def render(df: pd.DataFrame) -> None:
    st.title("Historical Trends")
    st.caption("Temporal dynamics across daily, chronological monthly, yearly, seasonal, and weekday/weekend slices.")

    all_cities = ["All Cities"] + sorted(df["city"].unique().tolist())
    min_date = df["date"].min().date()
    max_date = df["date"].max().date()

    c1, c2 = st.columns([1, 1])
    with c1:
        city_choice = st.selectbox("City Scope", options=all_cities, key="trends_city")
    with c2:
        date_range = st.date_input(
            "Date Range",
            value=(min_date, max_date),
            min_value=min_date,
            max_value=max_date,
            key="trends_dates",
        )

    start_d = date_range[0] if isinstance(date_range, (tuple, list)) and len(date_range) >= 1 else min_date
    end_d = date_range[1] if isinstance(date_range, (tuple, list)) and len(date_range) == 2 else max_date
    city_filter = None if city_choice == "All Cities" else city_choice

    trends = get_historical_trends(df, city=city_filter, start_date=start_d, end_date=end_d)
    if trends["daily"].empty:
        st.warning("No data available for the selected city and date range.")
        return

    render_section_header("Daily PM-Based AQI Trajectory", f"Scope: {city_choice}")
    fig_daily = px.line(
        trends["daily"],
        x="date",
        y="india_aqi_pm",
        title="Daily Average PM-Based AQI",
        labels={"date": "Date", "india_aqi_pm": "PM-Based AQI"},
    )
    fig_daily.update_traces(line_color="#38bdf8", line_width=1.5)
    st.plotly_chart(apply_theme(fig_daily, height=360), use_container_width=True)

    col_m, col_y = st.columns(2)
    with col_m:
        fig_month = px.bar(
            trends["monthly"],
            x="month_name",
            y="india_aqi_pm",
            color="india_aqi_pm",
            color_continuous_scale=["#22c55e", "#eab308", "#ef4444"],
            title="Monthly Average AQI (Chronological Order)",
            labels={"month_name": "Month", "india_aqi_pm": "Avg PM-Based AQI"},
        )
        fig_month.update_layout(coloraxis_showscale=False)
        st.plotly_chart(apply_theme(fig_month, height=370), use_container_width=True)

    with col_y:
        fig_year = px.bar(
            trends["yearly"],
            x="year",
            y="india_aqi_pm",
            text="india_aqi_pm",
            title="Year-over-Year Average AQI",
            labels={"year": "Year", "india_aqi_pm": "Avg PM-Based AQI"},
        )
        fig_year.update_traces(marker_color="#06b6d4", texttemplate="%{text:.1f}", textposition="outside")
        fig_year.update_xaxes(type="category")
        st.plotly_chart(apply_theme(fig_year, height=370), use_container_width=True)

    col_s, col_w = st.columns(2)
    with col_s:
        fig_season = px.bar(
            trends["seasonal"],
            x="season",
            y="india_aqi_pm",
            color="india_aqi_pm",
            color_continuous_scale=["#22c55e", "#eab308", "#ef4444"],
            title="Seasonal Pollution Patterns",
            labels={"season": "Season", "india_aqi_pm": "Avg PM-Based AQI"},
        )
        fig_season.update_layout(coloraxis_showscale=False)
        st.plotly_chart(apply_theme(fig_season, height=360), use_container_width=True)

    with col_w:
        fig_wk = px.bar(
            trends["weekday_weekend"],
            x="day_type",
            y=["india_aqi_pm", "pm2_5_mean", "no2_mean"],
            barmode="group",
            title="Weekday vs Weekend Comparison",
            labels={"day_type": "", "value": "Average Value", "variable": "Metric"},
        )
        st.plotly_chart(apply_theme(fig_wk, height=360), use_container_width=True)
