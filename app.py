"""Main Streamlit entry point for Air Pollution Intelligence & AI Prediction System."""

from __future__ import annotations

import streamlit as st

from src.data.loader import get_dataset_summary, load_features_data
from src.ui.pages import (
    page_assistant,
    page_city,
    page_executive,
    page_pollutants,
    page_prediction,
    page_trends,
    page_weather,
)
from src.ui.styles import inject_custom_css

st.set_page_config(
    page_title="Air Pollution Intelligence",
    page_icon="🌍",
    layout="wide",
    initial_sidebar_state="expanded",
)

inject_custom_css()


@st.cache_data(show_spinner="Loading air pollution intelligence dataset...")
def get_cached_data():
    return load_features_data()


PAGES = {
    "Executive Overview": page_executive.render,
    "City Intelligence": page_city.render,
    "Historical Trends": page_trends.render,
    "Pollutant Analysis": page_pollutants.render,
    "Weather Intelligence": page_weather.render,
    "AI Prediction Centre": page_prediction.render,
    "AirCare Assistant": page_assistant.render,
}


def main() -> None:
    try:
        df = get_cached_data()
    except Exception as exc:
        st.error(f"Failed to load dataset: {exc}")
        st.stop()

    summary = get_dataset_summary(df)

    with st.sidebar:
        st.markdown("## 🌍 Air Pollution Intelligence")
        st.caption("India Environmental Analytics & AI Forecasting")
        st.markdown("---")
        selected_page = st.radio(
            "Navigation",
            options=list(PAGES.keys()),
            label_visibility="collapsed",
        )
        st.markdown("---")
        st.caption(
            f"**Dataset:** {summary['rows']:,} rows × {summary['columns']} cols\n\n"
            f"**Cities:** {summary['cities']} ({summary['states']} states)\n\n"
            f"**Window:** {summary['start_date']} → {summary['end_date']}\n\n"
            "Primary Metric: `india_aqi_pm` (Modelled CAMS/Open-Meteo data)"
        )

    PAGES[selected_page](df)


if __name__ == "__main__":
    main()
