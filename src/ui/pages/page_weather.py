"""Page 5: Weather Intelligence."""

from __future__ import annotations

import pandas as pd
import plotly.express as px
import streamlit as st

from src.analysis.analytics_service import get_weather_correlations
from src.ui.charts import apply_theme
from src.ui.styles import render_disclosure_banner, render_section_header
from src.utils.config import WEATHER_COLUMNS


def render(df: pd.DataFrame) -> None:
    st.title("Weather Intelligence")
    render_disclosure_banner(
        "Explores statistical associations between meteorological conditions (temperature, humidity, wind speed, precipitation) "
        "and particulate pollution. Association does NOT imply causation."
    )

    all_cities = ["All Cities"] + sorted(df["city"].unique().tolist())
    c1, c2 = st.columns(2)
    with c1:
        city_choice = st.selectbox("City Scope", options=all_cities, key="weather_city")
    with c2:
        weather_var = st.selectbox(
            "Weather Variable",
            options=list(WEATHER_COLUMNS.keys()),
            format_func=lambda c: f"{WEATHER_COLUMNS[c]['label']} ({WEATHER_COLUMNS[c]['unit']})",
            key="weather_var",
        )

    city_filter = None if city_choice == "All Cities" else city_choice
    sub = df[df["city"] == city_filter] if city_filter else df
    res = get_weather_correlations(df, city=city_filter)

    col_a, col_b = st.columns([1.15, 1])
    with col_a:
        sample_sub = sub.sample(min(len(sub), 5000), random_state=42)
        w_meta = WEATHER_COLUMNS[weather_var]
        fig_scatter = px.scatter(
            sample_sub,
            x=weather_var,
            y="india_aqi_pm",
            color="season",
            opacity=0.45,
            title=f"{w_meta['label']} vs PM-Based AQI ({city_choice})",
            labels={
                weather_var: f"{w_meta['label']} ({w_meta['unit']})",
                "india_aqi_pm": "PM-Based AQI",
            },
        )
        st.plotly_chart(apply_theme(fig_scatter, height=400), use_container_width=True)

    with col_b:
        fig_corr = px.imshow(
            res["correlation_matrix"],
            text_auto=True,
            color_continuous_scale="RdBu_r",
            zmin=-1,
            zmax=1,
            title="Weather vs Pollution Correlation Heatmap",
        )
        st.plotly_chart(apply_theme(fig_corr, height=400), use_container_width=True)

    render_section_header("Monthly Co-Movement & Physical Context", "Comparing monthly mean temperature/wind/humidity against PM-based AQI.")
    monthly_w = (
        sub.groupby(["month", "month_name"], as_index=False)
        .agg(
            india_aqi_pm=("india_aqi_pm", "mean"),
            weather_val=(weather_var, "mean"),
        )
        .sort_values("month")
    )
    fig_trend = px.line(
        monthly_w,
        x="month_name",
        y=["india_aqi_pm", "weather_val"],
        markers=True,
        title=f"Monthly Mean PM-Based AQI vs {WEATHER_COLUMNS[weather_var]['label']}",
        labels={"month_name": "Month", "value": "Average Value", "variable": "Series"},
    )
    st.plotly_chart(apply_theme(fig_trend, height=350), use_container_width=True)

    with st.expander("Interpretation Notes: Possible Physical Mechanisms"):
        st.markdown(
            "- **Lower Temperature & Inversion (Winter)**: Cooler winter air and shallow boundary layers can trap PM2.5/PM10 near the surface.\n"
            "- **Wind Speed**: Higher wind speeds often aid atmospheric dispersion, though strong dry winds can also resuspend coarse dust.\n"
            "- **Precipitation**: Rainfall frequently reduces airborne particulate concentrations via wet deposition (washout).\n"
            "- **Humidity**: High humidity can accompany stagnant fog/haze conditions or hygroscopic particle growth, while monsoon humidity coincides with rain washout."
        )
