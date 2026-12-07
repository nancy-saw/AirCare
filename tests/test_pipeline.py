"""Automated tests for data loading, analytics, ML features, prediction, and assistant tools."""

from __future__ import annotations

import unittest

from src.analysis.analytics_service import (
    get_city_profile,
    get_executive_kpis,
    get_historical_trends,
    get_pollutant_stats,
    get_weather_correlations,
)
from src.chatbot.tools import build_assistant_tools
from src.data.loader import load_features_data
from src.features.lag_features import build_forecasting_features
from src.models.train_forecaster import chronological_split
from src.prediction.predictor import get_model_evaluation_summary, predict_city_horizon
from src.utils.config import MONTH_ORDER


class TestAirPollutionPlatform(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.df = load_features_data()

    def test_dataset_dimensions_and_cities(self) -> None:
        self.assertGreaterEqual(len(self.df), 78500)
        self.assertEqual(self.df["city"].nunique(), 50)
        self.assertIn("india_aqi_pm", self.df.columns)
        self.assertIn("temperature_range_c", self.df.columns)

    def test_analytics_services(self) -> None:
        kpis = get_executive_kpis(self.df)
        self.assertEqual(kpis["total_cities"], 50)
        self.assertGreater(kpis["avg_aqi_pm"], 0)

        delhi = get_city_profile(self.df, "Delhi")
        self.assertEqual(delhi["state"], "Delhi")
        self.assertGreater(delhi["avg_aqi_pm"], 100)

        trends = get_historical_trends(self.df, city="Delhi")
        months = trends["monthly"]["month_name"].astype(str).tolist()
        self.assertEqual(months, MONTH_ORDER)

        poll = get_pollutant_stats(self.df, city="Delhi")
        self.assertEqual(len(poll["summary"]), 7)

        weather = get_weather_correlations(self.df, city="Delhi")
        self.assertFalse(weather["aqi_correlations"].empty)

    def test_lag_features_no_leakage_and_chronological_split(self) -> None:
        feat_df, feature_cols = build_forecasting_features(self.df, target_col="india_aqi_pm")
        self.assertIn("india_aqi_pm_lag1", feature_cols)

        # Verify lag1 for Delhi matches previous day's actual india_aqi_pm
        delhi = feat_df[feat_df["city"] == "Delhi"].sort_values("date").reset_index(drop=True)
        self.assertAlmostEqual(
            delhi.loc[1, "india_aqi_pm_lag1"],
            delhi.loc[0, "india_aqi_pm"],
            places=4,
        )

        train, val, test = chronological_split(feat_df)
        self.assertLess(train["date"].max(), val["date"].min())
        self.assertLess(val["date"].max(), test["date"].min())

    def test_prediction_and_evaluation_artifacts(self) -> None:
        eval_summary = get_model_evaluation_summary("india_aqi_pm")
        self.assertIn("random_forest", eval_summary["models"])
        self.assertIn("gradient_boosting", eval_summary["models"])
        self.assertIn("persistence_baseline", eval_summary["models"])

        fc1 = predict_city_horizon(self.df, "Delhi", "india_aqi_pm", "random_forest", horizon_days=1)
        self.assertEqual(len(fc1["forecasts"]), 1)
        self.assertFalse(fc1["is_recursive"])

        fc3 = predict_city_horizon(self.df, "Delhi", "pm2_5_mean", "gradient_boosting", horizon_days=3)
        self.assertEqual(len(fc3["forecasts"]), 3)
        self.assertTrue(fc3["is_recursive"])

    def test_chatbot_grounded_tools(self) -> None:
        tools = {fn.__name__: fn for fn in build_assistant_tools(self.df)}
        res = tools["compare_cities_tool"](["Delhi", "Mumbai"])
        self.assertEqual(len(res["compared_cities"]), 2)
        guide = tools["explain_aqi_and_health"]("Poor")
        self.assertEqual(guide["category"]["range"], "201-300")


if __name__ == "__main__":
    unittest.main()
