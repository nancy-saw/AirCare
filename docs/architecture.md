# System Architecture

## Overview
The **Air Pollution Intelligence & AI Prediction System** is organized into four clean layers:

1. **Data Layer (`src/data/`, `src/features/`, `src/utils/`)**
   - `download_dataset.py`, `inspect_data.py`, `quality_checks.py`, `prepare_dataset.py`, `feature_engineering.py`: Reproducible raw-to-processed pipeline producing `data/processed/air_pollution_master.csv` and `data/processed/air_pollution_features.csv`.
   - `loader.py`: Validated dataset loading and metadata summaries.
   - `lag_features.py`: Leak-free per-city lag (`1, 2, 3, 7` days) and rolling (`3, 7` days) feature engineering.

2. **Analytics & ML Layer (`src/analysis/`, `src/models/`, `src/prediction/`)**
   - `analytics_service.py`: Reusable KPI, ranking, comparison, historical trend, pollutant, outlier, and weather correlation functions.
   - `train_forecaster.py`: Chronological train/validation/test training of Persistence, Random Forest, and Gradient Boosting regressors for `india_aqi_pm` and `pm2_5_mean`.
   - `predictor.py`: Model inference with uncertainty bounds and evaluation artifact retrieval.

3. **AI Assistant & Knowledge Layer (`src/chatbot/`, `src/rag/`)**
   - `knowledge_base.py`: India AQI category definitions, health advisories, and dataset caveats.
   - `tools.py`: Grounded Python tool functions bound to the live dataset and ML models.
   - `assistant.py`: Multi-turn `AirCareAssistant` using the official `google-genai` SDK.

4. **Presentation Layer (`app.py`, `src/ui/`)**
   - `app.py`: Streamlit entry point with sidebar navigation and cached dataset loading.
   - `src/ui/styles.py`, `src/ui/charts.py`, `src/ui/pages/`: Dark environmental theme and 7 interactive pages.
