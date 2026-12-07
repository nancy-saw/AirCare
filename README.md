# Air Pollution Intelligence & AI Prediction System

An interactive environmental analytics, machine learning forecasting, and Gemini-powered AI assistant platform for 50 Indian cities.

## Key Features
- **Executive Overview**: Dynamic KPIs, India geographical map, AQI category distribution, and top/bottom city rankings.
- **City Intelligence**: Searchable city profiles, state/regional metadata, and multi-city comparisons.
- **Historical Trends**: Daily, chronological monthly, yearly, seasonal, and weekday vs. weekend analysis.
- **Pollutant Analysis**: PM2.5, PM10, NO2, SO2, O3, CO, and Dust distributions, correlations, and IQR outlier inspection.
- **Weather Intelligence**: Meteorological correlations and scatter analysis against particulate pollution.
- **AI Prediction Centre**: Leak-free chronological Random Forest & Gradient Boosting forecasters benchmarked against a persistence baseline (MAE, RMSE, R²).
- **AirCare Assistant**: Grounded multi-turn chatbot using `google-genai` and Python analytics/forecasting tools.

## Setup & Usage

1. **Create and activate virtual environment**
   ```powershell
   python -m venv .venv
   .venv\Scripts\Activate.ps1
   pip install -r requirements.txt
   ```

2. **Configure environment variables** (for AirCare Assistant)
   Copy `.env.example` to `.env` and set `GEMINI_API_KEY`.

3. **Run data & ML pipeline** (if `data/processed/` or `artifacts/` are not yet generated)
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

5. **Run Tests**
   ```powershell
   python -m unittest discover -s tests -v
   ```

## Important Caveat
This platform uses modelled air-quality data (`AkshayKarthick/india-weather-air-quality`), not direct CPCB ground-station observations. Because CAMS modelled ozone can dominate `india_aqi`, `india_aqi_pm` is used as the primary AQI metric. See [docs/limitations.md](docs/limitations.md) for details.
