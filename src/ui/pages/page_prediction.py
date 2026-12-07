"""Page 6: AI Prediction Centre."""

from __future__ import annotations

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from src.prediction.predictor import (
    get_model_evaluation_summary,
    get_test_predictions,
    predict_city_horizon,
)
from src.ui.charts import apply_theme
from src.ui.styles import render_disclosure_banner, render_kpi_card, render_section_header


def render(df: pd.DataFrame) -> None:
    st.title("AI Prediction Centre")
    render_disclosure_banner(
        "Forecasts use leak-free per-city historical lags (1, 3, 7 days), previous-day weather, and calendar features, "
        "evaluated on strict chronological train/validation/test splits. No future weather forecast API is integrated."
    )

    all_cities = sorted(df["city"].unique().tolist())
    c1, c2, c3, c4 = st.columns(4)
    with c1:
        default_idx = all_cities.index("Delhi") if "Delhi" in all_cities else 0
        city = st.selectbox("Select City", options=all_cities, index=default_idx, key="pred_city")
    with c2:
        target_col = st.selectbox(
            "Target Metric",
            options=["india_aqi_pm", "pm2_5_mean"],
            format_func=lambda t: "PM-Based AQI (india_aqi_pm)" if t == "india_aqi_pm" else "PM2.5 (µg/m³)",
            key="pred_target",
        )
    with c3:
        model_name = st.selectbox(
            "Model",
            options=["random_forest", "gradient_boosting"],
            format_func=lambda m: "Random Forest Regressor" if m == "random_forest" else "Gradient Boosting Regressor",
            key="pred_model",
        )
    with c4:
        horizon_days = st.selectbox(
            "Forecast Horizon",
            options=[1, 3, 7],
            format_func=lambda h: "Next Day (1 day)" if h == 1 else f"{h} Days (Recursive)",
            key="pred_horizon",
        )

    try:
        result = predict_city_horizon(
            df,
            city=city,
            target_col=target_col,
            model_name=model_name,
            horizon_days=horizon_days,
        )
        eval_summary = get_model_evaluation_summary(target_col)
        test_preds = get_test_predictions(target_col, city=city)
    except FileNotFoundError as exc:
        st.error(str(exc))
        return

    if result["is_recursive"]:
        st.warning(result["note"])

    unit = "AQI" if target_col == "india_aqi_pm" else "µg/m³"
    first_fc = result["forecasts"][0]
    k1, k2, k3, k4 = st.columns(4)
    with k1:
        render_kpi_card("Last Observed", f"{result['last_observed_value']:.1f} {unit}", result["last_observed_date"])
    with k2:
        render_kpi_card("Next-Day Forecast", f"{first_fc['predicted']:.1f} {unit}", first_fc["date"])
    with k3:
        render_kpi_card("Uncertainty Band", f"{first_fc['lower_bound']:.1f} – {first_fc['upper_bound']:.1f}", "10th–90th / interval")
    with k4:
        test_m = eval_summary["models"][model_name]["test"]
        render_kpi_card("Test R² / MAE", f"{test_m['r2']:.3f}", f"MAE: {test_m['mae']:.2f} | RMSE: {test_m['rmse']:.2f}")

    # Historical vs Forecast Chart
    render_section_header("Recent History & Forecast Trajectory", f"Last 30 observed days for {city} followed by {horizon_days}-day forecast.")
    recent_hist = df[df["city"] == city].sort_values("date").tail(30)
    fc_df = pd.DataFrame(result["forecasts"])
    fc_df["date"] = pd.to_datetime(fc_df["date"])

    fig_fc = go.Figure()
    fig_fc.add_trace(
        go.Scatter(
            x=recent_hist["date"],
            y=recent_hist[target_col],
            mode="lines+markers",
            name="Observed History",
            line=dict(color="#38bdf8", width=2),
        )
    )
    fig_fc.add_trace(
        go.Scatter(
            x=fc_df["date"],
            y=fc_df["predicted"],
            mode="lines+markers",
            name="Predicted",
            line=dict(color="#10b981", width=2.5, dash="dash"),
        )
    )
    fig_fc.add_trace(
        go.Scatter(
            x=pd.concat([fc_df["date"], fc_df["date"][::-1]]),
            y=pd.concat([fc_df["upper_bound"], fc_df["lower_bound"][::-1]]),
            fill="toself",
            fillcolor="rgba(16, 185, 129, 0.18)",
            line=dict(color="rgba(255,255,255,0)"),
            name="Uncertainty Band",
        )
    )
    fig_fc.update_layout(title=f"{city}: Observed vs Forecast ({target_col})")
    st.plotly_chart(apply_theme(fig_fc, height=390), use_container_width=True)

    st.dataframe(fc_df, use_container_width=True, hide_index=True)

    # Model Evaluation & Test Period Comparison
    render_section_header("Chronological Model Evaluation", "Comparing ML models against the persistence baseline (y_hat(t) = y(t-1)).")
    metric_rows = []
    for m_key, m_vals in eval_summary["models"].items():
        metric_rows.append(
            {
                "Model": m_key.replace("_", " ").title(),
                "Val MAE": m_vals["validation"]["mae"],
                "Val RMSE": m_vals["validation"]["rmse"],
                "Val R²": m_vals["validation"]["r2"],
                "Test MAE": m_vals["test"]["mae"],
                "Test RMSE": m_vals["test"]["rmse"],
                "Test R²": m_vals["test"]["r2"],
            }
        )
    st.dataframe(pd.DataFrame(metric_rows), use_container_width=True, hide_index=True)

    if not test_preds.empty:
        fig_test = go.Figure()
        fig_test.add_trace(
            go.Scatter(x=test_preds["date"], y=test_preds["actual"], name="Actual", line=dict(color="#94a3b8", width=1.6))
        )
        fig_test.add_trace(
            go.Scatter(
                x=test_preds["date"],
                y=test_preds[model_name],
                name=f"Predicted ({model_name.replace('_', ' ').title()})",
                line=dict(color="#06b6d4", width=1.6),
            )
        )
        fig_test.update_layout(title=f"{city}: Test Period Actual vs Predicted ({eval_summary['splits']['test']['start']} to {eval_summary['splits']['test']['end']})")
        st.plotly_chart(apply_theme(fig_test, height=360), use_container_width=True)
