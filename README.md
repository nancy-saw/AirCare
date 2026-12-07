# Air Pollution Intelligence & AI Prediction System

An end-to-end environmental data analytics, machine learning forecasting, and Gemini-powered conversational intelligence platform covering **50 Indian cities** across **30 states** (`79,250` daily records from `2022-08-05` to `2026-12-06`).

---

## 1. Executive Summary

Urban air quality in India exhibits strong spatial, seasonal, and meteorological variability. This project transforms raw daily weather and modelled air-quality datasets (`AkshayKarthick/india-weather-air-quality`) into an interactive Streamlit intelligence platform featuring:

- **7 Interactive Dashboard Modules**: Executive Overview, City Intelligence, Historical Trends, Pollutant Analysis, Weather Intelligence, AI Prediction Centre, and AirCare Assistant.
- **Leak-Free ML Forecasting**: Per-city lag and rolling-window forecasters (Random Forest & Gradient Boosting) benchmarked against a persistence baseline on strict chronological splits.
- **Grounded AI Assistant (AirCare)**: Multi-turn chatbot powered by Google Gemini (`google-genai`) that retrieves exact numerical answers from Python analytics and ML inference tools.

### Key Dataset Findings (Observed)
| Metric | Value |
| :--- | :--- |
| **Total Monitored Cities** | `50` cities (`30` states, `6` regions) |
| **Air Quality Coverage** | `2022-08-05` to `2026-12-06` (`79,250` city-days) |
| **Overall Avg PM-Based AQI (`india_aqi_pm`)** | `70.61` (Overall `india_aqi`: `146.45`) |
| **Overall Avg PM2.5 / PM10** | `35.91 µg/m³` / `56.34 µg/m³` |
| **Most Polluted Cities (Avg `india_aqi_pm`)** | Agra (`193.15`), Delhi (`184.32`), Kanpur (`139.17`) |

---

## 2. Data Engineering & Quality Verification

The data pipeline (`src/data/`) performs automated ingestion, validation, merging, and feature engineering:

1. **Ingestion (`download_dataset.py`)**: Fetches `weather_daily.csv` (`126,600 × 14`), `air_quality_daily.csv` (`79,250 × 19`), and `cities.csv` (`50 × 6`).
2. **Quality Checks (`quality_checks.py`)**: Verified `0` invalid dates, `0` city-date duplicates, `0` missing city references, and `0` physical consistency violations (temperature bounds, negative concentrations, humidity/hours bounds).
3. **Integration (`prepare_dataset.py`)**: Strict `one_to_one` merge on `(city, date)` and `many_to_one` merge with city metadata (`79,250 × 36` → `data/processed/air_pollution_master.csv`).
4. **Feature Engineering (`feature_engineering.py`)**: Adds `14` calendar, cyclical (`sin`/`cos`), and diurnal temperature range (`temperature_range_c`) features (`79,250 × 50` → `data/processed/air_pollution_features.csv`).

### Primary Metric Choice: `india_aqi_pm` vs `india_aqi`
Because CAMS modelled ozone (`o3_8h_max`) frequently dominates the overall `india_aqi` calculation (pushing 59.3% of city-days into `Moderate`), this platform uses **`india_aqi_pm`** (PM-based AQI) as its primary particulate metric while retaining `india_aqi` for comparison.

![PM-Based AQI vs Overall India AQI Category Distribution](docs/images/aqi_category_comparison.png)

---

## 3. Exploratory & Spatial Insights

### City-Level Pollution Disparity
Northern Indo-Gangetic Plain cities (Agra, Delhi, Kanpur) experience substantially higher particulate AQI than coastal and southern/northeastern cities.

![Top 10 Most Polluted vs Cleanest Cities](docs/images/top_bottom_cities_aqi.png)

### Temporal & Seasonal Dynamics
Particulate pollution peaks sharply in post-monsoon and winter months (October–January) and drops during the monsoon season (June–September).

![Chronological Monthly and Yearly Trends](docs/images/monthly_seasonal_trends.png)

### Pollutant & Meteorological Relationships
`india_aqi_pm` correlates strongly with `pm2_5_mean` and `pm10_mean`, and shows negative statistical association with temperature and precipitation. *(Correlation indicates statistical co-movement, not causation.)*

![Pollutant and Weather Correlation Matrix](docs/images/pollutant_weather_correlation.png)

---

## 4. Machine Learning Forecasting (`src/features/`, `src/models/`, `src/prediction/`)

### Methodology
- **No Target Leakage**: All pollutant lags (`1, 2, 3, 7` days), shifted rolling means/stds (`3, 7` days), cross-pollutant lags (`pm10_mean_lag1`, `no2_mean_lag1`), and weather lags (`lag1`) are computed separately per city and shifted by at least 1 day.
- **Chronological Split**:
  - **Train**: `< 2025-07-01`
  - **Validation**: `2025-07-01` to `2025-12-31`
  - **Test**: `>= 2026-01-01`
- **Uncertainty**: Random Forest intervals use the 10th–90th percentile across decision trees; Gradient Boosting uses test-set RMSE scaled by `sqrt(horizon)`. Multi-day horizons (`3` or `7` days) use recursive predictions and hold weather at latest observed values.

### Chronological Test-Set Performance

#### Target: `india_aqi_pm` (PM-Based AQI)
| Model | Test MAE | Test RMSE | Test R² |
| :--- | :---: | :---: | :---: |
| Persistence Baseline (`y(t-1)`) | `17.673` | `32.824` | `0.8294` |
| **Random Forest Regressor** | **`17.058`** | **`30.757`** | **`0.8502`** |
| Gradient Boosting Regressor | `17.213` | `30.773` | `0.8500` |

#### Target: `pm2_5_mean` (µg/m³)
| Model | Test MAE | Test RMSE | Test R² |
| :--- | :---: | :---: | :---: |
| Persistence Baseline (`y(t-1)`) | `7.428` | `11.487` | `0.8489` |
| Random Forest Regressor | `7.042` | `10.733` | `0.8681` |
| **Gradient Boosting Regressor** | **`7.036`** | **`10.682`** | **`0.8693`** |

![Model Evaluation and Delhi Test-Period Actual vs Predicted](docs/images/model_evaluation_actual_vs_pred.png)

---

## 5. System Architecture

```text
air-pollution-intelligence/
├── app.py                          # Streamlit multi-page entry point
├── .streamlit/config.toml          # Dark environmental theme config
├── requirements.txt
├── .env.example
├── src/
│   ├── data/                       # Ingestion, quality checks, integration, loader
│   ├── features/                   # Leak-free per-city lag & rolling feature builder
│   ├── analysis/                   # Reusable analytics service & report visual generator
│   ├── models/                     # Chronological ML training & evaluation
│   ├── prediction/                 # Forecasting & uncertainty service
│   ├── chatbot/                    # AirCare Assistant (google-genai) & grounded tools
│   ├── rag/                        # India AQI health guide & dataset caveats
│   ├── ui/                         # Custom CSS, Plotly charts, and 7 page modules
│   └── utils/                      # Config, paths, constants, env helpers
├── artifacts/
│   ├── models/                     # Trained .joblib bundles (gitignored)
│   └── evaluation/                 # Saved JSON metrics & test-period CSV predictions
├── docs/
│   ├── architecture.md
│   ├── methodology.md
│   ├── limitations.md
│   └── images/                     # Report figures
└── tests/
    └── test_pipeline.py            # Automated unit tests
```

---

## 6. Setup, Usage & Testing

1. **Create virtual environment & install dependencies**
   ```powershell
   python -m venv .venv
   .venv\Scripts\Activate.ps1
   pip install -r requirements.txt
   ```

2. **Configure Gemini API Key (for AirCare Assistant)**
   Copy `.env.example` to `.env` and set your `GEMINI_API_KEY`:
   ```env
   GEMINI_API_KEY=your_actual_key_here
   GEMINI_MODEL=gemini-3.5-flash-lite
   ```

3. **Run Data & ML Pipeline** *(if `data/processed/` or `artifacts/models/` are not present locally)*
   ```powershell
   python src\data\download_dataset.py
   python src\data\quality_checks.py
   python src\data\prepare_dataset.py
   python src\data\feature_engineering.py
   python -m src.models.train_forecaster
   ```

4. **Launch Streamlit Dashboard**
   ```powershell
   streamlit run app.py
   ```

5. **Run Automated Tests**
   ```powershell
   python -m unittest discover -s tests -v
   ```

---

## 7. Limitations & Disclosures

- **Modelled Data**: Uses CAMS/Open-Meteo modelled daily estimates (`AkshayKarthick/india-weather-air-quality`), not direct CPCB ground-station sensor readings.
- **No Live Weather Forecast API**: Multi-day horizons rely on recursive predictions with latest observed weather held constant, increasing uncertainty with horizon length.
- **Correlation vs. Causation**: Weather and pollutant heatmaps show statistical association, not causal proof.
- **Outliers**: Extreme pollution days are retained and analyzed in the Pollutant Analysis module rather than silently removed.

See [docs/methodology.md](docs/methodology.md), [docs/architecture.md](docs/architecture.md), and [docs/limitations.md](docs/limitations.md) for full details.
