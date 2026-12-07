"""Custom CSS styling and reusable UI cards for the dark environmental intelligence theme."""

from __future__ import annotations

import streamlit as st

CUSTOM_CSS = """
<style>
/* Global layout & typography */
.stApp {
    background-color: #0b1120;
    color: #f1f5f9;
}

section[data-testid="stSidebar"] {
    background-color: #0f172a;
    border-right: 1px solid #1e293b;
}

/* Metric / KPI cards */
.kpi-card {
    background: #111827;
    border: 1px solid #1e293b;
    border-radius: 12px;
    padding: 1rem 1.15rem;
    margin-bottom: 0.75rem;
}
.kpi-label {
    font-size: 0.78rem;
    font-weight: 600;
    text-transform: uppercase;
    letter-spacing: 0.05em;
    color: #94a3b8;
    margin-bottom: 0.35rem;
}
.kpi-value {
    font-size: 1.65rem;
    font-weight: 700;
    color: #f8fafc;
    line-height: 1.2;
}
.kpi-sub {
    font-size: 0.78rem;
    color: #38bdf8;
    margin-top: 0.25rem;
}

/* Section header */
.section-header {
    border-left: 3px solid #06b6d4;
    padding-left: 0.75rem;
    margin: 1.25rem 0 0.75rem 0;
}
.section-header h3 {
    margin: 0;
    font-size: 1.15rem;
    color: #f8fafc;
}
.section-header p {
    margin: 0.2rem 0 0 0;
    font-size: 0.85rem;
    color: #94a3b8;
}

/* Subtle info / disclosure banner */
.info-banner {
    background: rgba(6, 182, 212, 0.08);
    border: 1px solid rgba(6, 182, 212, 0.28);
    border-radius: 10px;
    padding: 0.75rem 1rem;
    font-size: 0.86rem;
    color: #cbd5e1;
    margin-bottom: 1rem;
}
</style>
"""


def inject_custom_css() -> None:
    """Inject the application CSS into the current Streamlit page."""
    st.markdown(CUSTOM_CSS, unsafe_allow_html=True)


def render_kpi_card(label: str, value: str, subtitle: str = "") -> None:
    """Render a styled KPI card."""
    sub_html = f'<div class="kpi-sub">{subtitle}</div>' if subtitle else ""
    st.markdown(
        f"""
        <div class="kpi-card">
            <div class="kpi-label">{label}</div>
            <div class="kpi-value">{value}</div>
            {sub_html}
        </div>
        """,
        unsafe_allow_html=True,
    )


def render_section_header(title: str, description: str = "") -> None:
    """Render a clean accented section header."""
    desc_html = f"<p>{description}</p>" if description else ""
    st.markdown(
        f"""
        <div class="section-header">
            <h3>{title}</h3>
            {desc_html}
        </div>
        """,
        unsafe_allow_html=True,
    )


def render_disclosure_banner(text: str) -> None:
    """Render a subtle methodology/limitation disclosure banner."""
    st.markdown(f'<div class="info-banner">{text}</div>', unsafe_allow_html=True)
