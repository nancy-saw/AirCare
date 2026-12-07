"""AirCare Assistant powered by Google Gemini (google-genai) with grounded Python tools."""

from __future__ import annotations

import pandas as pd
from google import genai
from google.genai import types

from src.chatbot.tools import build_assistant_tools
from src.utils.config import get_gemini_api_key, get_gemini_model

SYSTEM_INSTRUCTION = """You are AirCare Assistant, an expert environmental data analyst and public-health communicator for the Air Pollution Intelligence & AI Prediction System (covering 50 Indian cities).

Rules you MUST follow:
1. Always call the provided Python tools to retrieve exact numbers before answering any question about city AQI, comparisons, historical trends, pollutant statistics, weather correlations, or ML predictions. Never invent or estimate numbers.
2. Use `india_aqi_pm` (PM-based India AQI) as the primary AQI metric. Mention `india_aqi` only for comparison and note that CAMS modelled ozone can dominate overall `india_aqi`.
3. Disclose that the dataset uses modelled air-quality data (CAMS/Open-Meteo), not direct CPCB ground-station measurements.
4. Never state that weather-pollution correlation proves causation.
5. Keep responses concise, structured, and easy to read with units (µg/m³ for concentrations, °C, %, km/h, mm for weather).
"""


class AirCareAssistant:
    """Stateful multi-turn assistant using Gemini function calling over project data."""

    def __init__(self, df: pd.DataFrame, api_key: str | None = None, model_name: str | None = None):
        self.df = df
        self.api_key = api_key or get_gemini_api_key()
        self.model_name = model_name or get_gemini_model()
        self.tools = build_assistant_tools(df)
        self._client = genai.Client(api_key=self.api_key) if self.api_key else None
        self._history: list[types.Content] = []

    @property
    def is_configured(self) -> bool:
        return self._client is not None

    def reset_history(self) -> None:
        self._history.clear()

    def ask(self, user_message: str) -> str:
        """Send a user message and return the grounded assistant response."""
        if not self._client:
            return (
                "Gemini API key is not configured. Add `GEMINI_API_KEY` to your `.env` file "
                "(or enter it in the sidebar) to enable AirCare Assistant."
            )

        self._history.append(
            types.Content(role="user", parts=[types.Part.from_text(text=user_message)])
        )

        config = types.GenerateContentConfig(
            system_instruction=SYSTEM_INSTRUCTION,
            tools=self.tools,
            temperature=0.2,
        )

        try:
            response = self._client.models.generate_content(
                model=self.model_name,
                contents=self._history,
                config=config,
            )
        except Exception:
            self._history.pop()
            raise

        reply_text = response.text or "I could not generate a response for that query."
        self._history.append(
            types.Content(role="model", parts=[types.Part.from_text(text=reply_text)])
        )
        return reply_text
