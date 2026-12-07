# MASTER PROJECT IMPLEMENTATION PROMPT
## Air Pollution Intelligence & AI Prediction System

Act as a Senior Python Full-Stack Developer, Data Scientist, Machine Learning Engineer, UI/UX Designer and AI Engineer.

I am developing an advanced academic project titled:

**Air Pollution Intelligence & AI Prediction System**

Your responsibility is to help me transform my existing Python data-analysis project into a complete, professional, interactive, AI-powered environmental intelligence platform.

This is an existing project. Do not start from scratch. First inspect the repository, understand the existing code, datasets, dependencies and folder structure. Preserve all completed work.

---

## 1. EXISTING PROJECT ENVIRONMENT

Project folder:

`air-pollution-intelligence`

Development environment:
- Windows
- Visual Studio Code
- Python 3.13
- Virtual environment: `.venv`
- Git and GitHub
- Main application: Streamlit

Current technology stack:
- Python
- Pandas
- NumPy
- Matplotlib
- Seaborn
- Plotly
- Scikit-learn
- Streamlit
- Google Gemini API
- google-genai
- python-dotenv

Do not replace the technology stack without explaining why and receiving my approval.

---

## 2. EXISTING DATASETS AND COMPLETED WORK

The project uses the Hugging Face dataset:

`AkshayKarthick/india-weather-air-quality`

Three original datasets are available:

- `data/raw/cities.csv`
- `data/raw/weather_daily.csv`
- `data/raw/air_quality_daily.csv`

Completed data engineering:

1. Downloaded all three datasets.
2. Inspected columns, data types and distributions.
3. Checked missing values and duplicate records.
4. Validated dates and pollutant values.
5. Validated city references.
6. Checked weather consistency.
7. Merged air-quality and weather datasets.
8. Merged city metadata.
9. Created calendar and cyclical features.
10. Saved the integrated datasets.

Current processed files:

- `data/processed/air_pollution_master.csv`
- `data/processed/air_pollution_features.csv`

Verified dimensions:

- Master dataset: 78,500 records × 36 columns.
- Feature-engineered dataset: 78,500 records × 50 columns.
- 50 cities.
- Air-quality date range: 2022-08-05 to 2026-11-21.
- Weather date range: 2020-01-01 to 2026-11-21.

Fourteen engineered features:

`year, month, month_name, day, day_of_week, day_name, day_of_year, quarter, is_weekend, month_sin, month_cos, day_of_year_sin, day_of_year_cos, temperature_range_c`

Important data interpretation:

- Use `india_aqi_pm` as the primary AQI metric.
- Retain `india_aqi` for comparison, but do not treat it as interchangeable with PM-based AQI.
- The dataset uses modelled air-quality data, not direct CPCB ground-station observations.
- Its documentation warns that CAMS ozone can dominate the overall India AQI calculation.
- Clearly disclose these limitations in the UI, methodology page and final documentation.
- Never silently delete extreme values without investigating and documenting them.

Existing data scripts should be inspected before making changes. Do not overwrite working scripts or processed datasets unnecessarily.

---

## 3. FIRST TASK: REPOSITORY AUDIT

Before implementing anything:

1. Inspect the entire project directory.
2. Read `requirements.txt`, `.gitignore`, README and all existing Python files.
3. Identify missing, empty, duplicated or broken modules.
4. Verify that both processed datasets exist.
5. Check the column names and data types.
6. Identify existing functionality that can be reused.
7. Produce a concise repository audit and proposed implementation sequence.

Do not delete or rename existing files without approval.

Do not regenerate or overwrite the datasets unless necessary.

---

## 4. REQUIRED APPLICATION ARCHITECTURE

Create a modular, maintainable application with a clean separation between:

- Data loading and validation
- Data analysis
- Visualization
- Machine learning
- Prediction services
- AI chatbot and RAG
- UI components
- Configuration and utilities

Suggested structure (adapt to the existing repository rather than duplicating existing modules):

```text
air-pollution-intelligence/
│
├── app.py
├── requirements.txt
├── README.md
├── .env.example
├── .gitignore
│
├── data/
│   ├── raw/
│   └── processed/
│
├── src/
│   ├── data/
│   ├── analysis/
│   ├── features/
│   ├── models/
│   ├── prediction/
│   ├── chatbot/
│   ├── rag/
│   └── utils/
│
├── app/
│   ├── pages/
│   ├── components/
│   ├── services/
│   └── styles/
│
├── artifacts/
│   ├── models/
│   └── evaluation/
│
├── docs/
│   ├── methodology.md
│   ├── architecture.md
│   └── limitations.md
│
└── tests/
```

Avoid unnecessary files and duplicate implementations.

---

## 5. UI/UX DESIGN REQUIREMENTS

Build a premium, modern environmental analytics interface.

Design direction:

- Professional environmental intelligence platform.
- Modern dark navy or charcoal theme with restrained green, cyan and blue accents.
- Clean typography.
- Consistent spacing and alignment.
- Rounded cards with subtle borders.
- Interactive charts.
- Responsive layout.
- Attractive sidebar navigation.
- Clear section titles and descriptions.
- Loading indicators and useful error messages.
- No excessive gradients, unnecessary animations or clutter.

The UI must feel like a real analytics product, not a basic college assignment.

Use Streamlit with custom CSS where useful and Plotly for interactive visualizations.

Use appropriate chart types, readable labels, legends and informative tooltips.

Do not sacrifice accessibility or readability for appearance.

---

## 6. REQUIRED DASHBOARD MODULES

Build the following pages.

### PAGE 1: EXECUTIVE OVERVIEW

Include:
- Total monitored cities.
- Latest available dataset date.
- Average PM-based AQI.
- Average PM2.5.
- Average PM10.
- AQI category distribution.
- India geographical visualization.
- Pollution overview.
- Top and bottom city comparisons.
- Date and city filters.

All KPIs must be dynamically calculated from the selected dataset and filters.

### PAGE 2: CITY INTELLIGENCE

Include:
- Searchable city selector.
- City ranking by average PM-based AQI.
- Individual city profile.
- State and regional information.
- City comparison.
- Pollution category distribution.
- City-wise historical trends.
- Interactive geographical visualization.

Allow users to compare multiple cities.

### PAGE 3: HISTORICAL TRENDS

Include:
- Daily AQI trend.
- Monthly average AQI.
- Yearly comparison.
- Seasonal patterns.
- Weekday versus weekend analysis.
- Date-range filters.
- City-specific trends.

Ensure monthly ordering is chronological rather than alphabetical.

### PAGE 4: POLLUTANT ANALYSIS

Analyze:
- PM2.5
- PM10
- NO2
- SO2
- O3
- CO
- Dust

Include:
- Pollutant distribution.
- Pollutant comparison.
- City-wise pollutant ranking.
- Correlation heatmap.
- Outlier investigation.
- Appropriate statistical summaries.

Do not imply that correlation proves causation.

### PAGE 5: WEATHER INTELLIGENCE

Analyze the relationship between:
- Temperature.
- Relative humidity.
- Wind speed.
- Precipitation.
- Pollution.

Include:
- Correlation heatmap.
- Scatter plots.
- Trend comparisons.
- City-level filters.
- Explanations of possible relationships.

### PAGE 6: AI PREDICTION CENTRE

Create a dedicated prediction interface.

Users should be able to:
- Select a city.
- Select a supported forecast horizon.
- Generate a prediction.
- View predicted PM2.5 or PM-based AQI.
- See historical versus predicted trends.
- See prediction uncertainty where supported.
- View model evaluation metrics.
- Compare actual and predicted values on the test period.

Use machine learning models:
- Random Forest Regressor.
- Gradient Boosting Regressor or another justified alternative.

Forecasting methodology:

- Prioritize next-day forecasting.
- Construct lag features separately for each city.
- Use previous-day, three-day and seven-day historical pollution information.
- Use only information genuinely available at prediction time.
- Prevent target leakage.
- Split data chronologically into training, validation and testing periods.
- Never use a random train/test split for forecasting evaluation.
- Compare against a simple persistence baseline.
- Evaluate using MAE, RMSE and R².
- Report limitations and uncertainty.
- Save trained models and evaluation results.

Do not claim to provide a genuine future weather forecast unless an actual weather forecasting source is integrated.

If multi-day forecasts use recursive predictions, clearly explain the increasing uncertainty.

If the historical dataset does not support a requested forecast horizon reliably, disable it or explain why.

### PAGE 7: AIRCARE ASSISTANT

Build an integrated AI chatbot named:

**AirCare Assistant**

Use the official Google Gemini Python SDK (`google-genai`).

The chatbot should support:

- Natural-language questions.
- City pollution questions.
- City comparisons.
- Historical trend questions.
- Pollutant statistics.
- Weather-pollution relationships.
- Model prediction requests.
- Simple explanations of AQI categories.
- Public-health information.
- Follow-up questions and conversation history.

The chatbot must retrieve numerical answers from actual Python data functions.

Create reusable tools/functions for:
- Getting city statistics.
- Comparing cities.
- Getting pollution trends.
- Getting pollutant statistics.
- Getting weather correlations.
- Retrieving model