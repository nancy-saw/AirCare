# Dataset & Model Limitations

1. **Modelled Air Quality Data**: The underlying dataset (`AkshayKarthick/india-weather-air-quality`) uses modelled daily air-quality estimates (CAMS/Open-Meteo), not direct CPCB ground-station sensor observations.
2. **Ozone Dominance in `india_aqi`**: CAMS modelled ozone (`o3_8h_max`) frequently dominates the overall `india_aqi` calculation. Therefore, `india_aqi_pm` is used as the primary particulate AQI metric.
3. **No Live Future Weather Forecast**: The AI Prediction Centre does not integrate an external weather forecasting API. Next-day predictions rely on previous-day weather (`lag1`), and multi-day horizons (`3` or `7` days) recursively feed predicted pollution values while holding weather constant—increasing uncertainty with horizon length.
4. **Correlation vs. Causation**: Weather-pollution and inter-pollutant correlations reflect statistical co-movement and seasonality, not causal proof.
5. **Extreme Values**: High-pollution outlier days are retained and surfaced in the Pollutant Analysis module rather than silently removed.
