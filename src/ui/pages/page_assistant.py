"""Page 7: AirCare Assistant."""

from __future__ import annotations

import pandas as pd
import streamlit as st

from src.chatbot.assistant import AirCareAssistant
from src.ui.styles import render_disclosure_banner
from src.utils.config import get_gemini_api_key


def render(df: pd.DataFrame) -> None:
    st.title("AirCare Assistant")
    render_disclosure_banner(
        "Powered by Google Gemini (`google-genai`) with grounded Python analytics and forecasting tools. "
        "All numerical answers are retrieved directly from the platform's dataset and trained ML models."
    )

    env_key = get_gemini_api_key()
    with st.sidebar:
        st.markdown("---")
        st.subheader("AirCare Assistant Config")
        manual_key = st.text_input(
            "Gemini API Key (optional override)",
            type="password",
            value="",
            help="Uses GEMINI_API_KEY from .env by default.",
            key="gemini_key_override",
        )
        if st.button("Clear Chat History", use_container_width=True):
            st.session_state.pop("aircare_messages", None)
            st.session_state.pop("aircare_agent", None)
            st.rerun()

    active_key = manual_key.strip() or env_key
    if (
        "aircare_agent" not in st.session_state
        or st.session_state.get("aircare_key_used") != active_key
    ):
        st.session_state["aircare_agent"] = AirCareAssistant(df, api_key=active_key)
        st.session_state["aircare_key_used"] = active_key

    assistant: AirCareAssistant = st.session_state["aircare_agent"]
    if "aircare_messages" not in st.session_state:
        st.session_state["aircare_messages"] = [
            {
                "role": "assistant",
                "content": (
                    "Hello! I am **AirCare Assistant**. Ask me about city AQI rankings, "
                    "city comparisons, historical trends, pollutant stats, weather correlations, "
                    "ML forecasts, or India AQI health categories."
                ),
            }
        ]

    if not assistant.is_configured:
        st.info(
            "No `GEMINI_API_KEY` detected. Add your key to `.env` (see `.env.example`) "
            "or paste it in the sidebar to start chatting."
        )

    # Starter prompts
    st.markdown("**Quick Prompts:**")
    q_cols = st.columns(4)
    starters = [
        "Which 5 cities have the highest average PM-based AQI?",
        "Compare Delhi, Mumbai, and Bengaluru air quality.",
        "Predict tomorrow's PM-based AQI for Delhi.",
        "How does wind speed correlate with PM-based AQI?",
    ]
    selected_starter = None
    for idx, prompt_text in enumerate(starters):
        if q_cols[idx].button(prompt_text, key=f"starter_{idx}", use_container_width=True):
            selected_starter = prompt_text

    for msg in st.session_state["aircare_messages"]:
        with st.chat_message(msg["role"]):
            st.markdown(msg["content"])

    user_input = st.chat_input("Ask AirCare Assistant about Indian air quality...")
    query = selected_starter or user_input

    if query:
        st.session_state["aircare_messages"].append({"role": "user", "content": query})
        with st.chat_message("user"):
            st.markdown(query)

        with st.chat_message("assistant"):
            with st.spinner("Querying data tools and generating response..."):
                try:
                    reply = assistant.ask(query)
                except Exception as exc:
                    reply = f"Error calling Gemini API: {exc}"
            st.markdown(reply)
        st.session_state["aircare_messages"].append({"role": "assistant", "content": reply})
