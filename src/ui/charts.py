"""Reusable Plotly chart builders with consistent dark environmental styling."""

from __future__ import annotations

import pandas as pd
import plotly.express as px
import plotly.graph_objects as go

from src.utils.config import AQI_CATEGORY_COLORS

PLOTLY_LAYOUT = dict(
    template="plotly_dark",
    paper_bgcolor="rgba(0,0,0,0)",
    plot_bgcolor="rgba(17,24,39,0.65)",
    font=dict(color="#e2e8f0", size=12),
    margin=dict(l=30, r=20, t=45, b=30),
    legend=dict(bgcolor="rgba(0,0,0,0)"),
)


def apply_theme(fig: go.Figure, height: int = 400) -> go.Figure:
    """Apply consistent dark navy styling to a Plotly figure."""
    fig.update_layout(**PLOTLY_LAYOUT, height=height)
    fig.update_xaxes(gridcolor="rgba(148,163,184,0.12)", zeroline=False)
    fig.update_yaxes(gridcolor="rgba(148,163,184,0.12)", zeroline=False)
    return fig


def build_india_geo_map(city_df: pd.DataFrame, metric_col: str = "avg_aqi_pm", title: str = "Monitored Indian Cities") -> go.Figure:
    """Build an interactive geographical scatter map focused on India."""
    fig = px.scatter_geo(
        city_df,
        lat="latitude",
        lon="longitude",
        color=metric_col,
        size=metric_col,
        hover_name="city",
        hover_data={
            "state": True,
            "region": True,
            "avg_aqi_pm": ":.1f",
            "avg_pm25": ":.1f",
            "avg_pm10": ":.1f",
            "latitude": False,
            "longitude": False,
        },
        color_continuous_scale=["#22c55e", "#eab308", "#f97316", "#ef4444"],
        size_max=22,
        title=title,
    )
    fig.update_geos(
        scope="asia",
        center=dict(lat=22.5, lon=80.0),
        projection_scale=4.2,
        showland=True,
        landcolor="#162032",
        showocean=True,
        oceancolor="#0b1120",
        showcountries=True,
        countrycolor="#334155",
        showcoastlines=True,
        coastlinecolor="#334155",
        bgcolor="rgba(0,0,0,0)",
    )
    return apply_theme(fig, height=460)


def build_aqi_category_bar(cat_df: pd.DataFrame, title: str = "PM-Based AQI Category Distribution") -> go.Figure:
    """Build an ordered bar chart for AQI category distribution."""
    fig = px.bar(
        cat_df,
        x="category",
        y="count",
        color="category",
        text="percentage",
        color_discrete_map=AQI_CATEGORY_COLORS,
        title=title,
        labels={"category": "AQI Category", "count": "City-Days", "percentage": "%"},
    )
    fig.update_traces(texttemplate="%{text:.1f}%", textposition="outside")
    fig.update_layout(showlegend=False)
    return apply_theme(fig, height=380)
