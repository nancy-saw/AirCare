# Methodology

## 1. Data Integration & Feature Engineering
- Source dataset: `AkshayKarthick/india-weather-air-quality` (50 Indian cities).
- Air quality and weather records are merged on `(city, date)` with strict `one_to_one` validation, then enriched with city metadata (`state`, `region`, `latitude`, `longitude`, `elevation_m`).
- Calendar, cyclical (`month_sin`, `month_cos`, `day_of_year_sin`, `day_of_year_cos`), and diurnal temperature range (`temperature_range_c`) features are added.

## 2. Primary AQI Metric
- `india_aqi_pm` (PM-based India AQI) is used as the primary AQI metric across all analytics and forecasting modules.
- `india_aqi` (overall India AQI) is retained for comparison only.

## 3. Forecasting Methodology
- **No Target Leakage**: All pollutant lags (`lag1`, `lag2`, `lag3`, `lag7`), rolling statistics (`roll_mean_3`, `roll_std_3`, `roll_mean_7`, `roll_std_7`), cross-pollutant lags, and weather lags are computed per city and shifted by at least 1 day.
- **Chronological Split**:
  - Train: `< 2025-07-01`
  - Validation: `2025-07-01` to `2025-12-31`
  - Test: `>= 2026-01-01`
- **Baseline & Models**: Random Forest Regressor and Gradient Boosting Regressor are benchmarked against a Persistence Baseline (`y_hat(t) = y(t-1)`) using MAE, RMSE, and R².
- **Uncertainty**: Random Forest intervals use the 10th–90th percentile across individual trees; Gradient Boosting intervals use test-set RMSE scaled by `sqrt(horizon)`. Multi-day horizons (`3` or `7` days) use recursive predictions and hold weather at latest observed values.
