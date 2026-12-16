"""Enterprise visual styling for NEXUS HR & IT Streamlit interface."""

from __future__ import annotations

import streamlit as st

ENTERPRISE_CSS = """
<style>
    @import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700&display=swap');

    :root {
        --nexus-navy-950: #080E1A;
        --nexus-navy-900: #0F172A;
        --nexus-navy-800: #1E293B;
        --nexus-slate-700: #334155;
        --nexus-slate-500: #64748B;
        --nexus-slate-200: #E2E8F0;
        --nexus-bg: #F8FAFC;
        --nexus-white: #FFFFFF;
        --nexus-blue: #2563EB;
        --nexus-violet: #7C3AED;
        --nexus-green-bg: #ECFDF5;
        --nexus-green-text: #047857;
        --nexus-amber-bg: #FFFBEB;
        --nexus-amber-text: #B45309;
        --nexus-neutral-bg: #F1F5F9;
        --nexus-neutral-text: #475569;
        --nexus-violet-bg: #F5F3FF;
        --nexus-violet-text: #6D28D9;
    }

    html, body, [class*="css"] {
        font-family: 'Inter', -apple-system, BlinkMacSystemFont, 'Segoe UI', sans-serif;
    }

    .stApp {
        background-color: var(--nexus-bg);
        color: var(--nexus-navy-900);
    }

    /* Hide default Streamlit footer & menu clutter while keeping sidebar toggle */
    #MainMenu {visibility: hidden;}
    footer {visibility: hidden;}

    .block-container {
        padding-top: 2rem;
        padding-bottom: 3rem;
        max-width: 1200px;
    }

    /* Dark Navy Enterprise Sidebar */
    section[data-testid="stSidebar"] {
        background: linear-gradient(180deg, var(--nexus-navy-950) 0%, var(--nexus-navy-900) 100%);
        border-right: 1px solid rgba(255, 255, 255, 0.08);
    }

    section[data-testid="stSidebar"] * {
        color: #E2E8F0;
    }

    section[data-testid="stSidebar"] .stRadio > label {
        color: #94A3B8 !important;
        font-size: 0.72rem;
        font-weight: 600;
        letter-spacing: 0.08em;
        text-transform: uppercase;
        margin-bottom: 0.4rem;
    }

    section[data-testid="stSidebar"] div[role="radiogroup"] > label {
        padding: 0.55rem 0.75rem;
        border-radius: 8px;
        margin-bottom: 0.2rem;
        transition: background-color 0.15s ease, border-color 0.15s ease;
        border: 1px solid transparent;
    }

    section[data-testid="stSidebar"] div[role="radiogroup"] > label:hover {
        background-color: rgba(37, 99, 235, 0.14);
        border-color: rgba(124, 58, 237, 0.3);
    }

    /* Sidebar Brand Box */
    .nexus-brand {
        padding: 0.5rem 0 1.25rem 0;
        border-bottom: 1px solid rgba(255, 255, 255, 0.1);
        margin-bottom: 1.25rem;
    }

    .nexus-brand-mark {
        display: inline-block;
        width: 10px;
        height: 10px;
        border-radius: 3px;
        background: linear-gradient(135deg, #3B82F6 0%, #8B5CF6 100%);
        margin-right: 8px;
    }

    .nexus-brand-title {
        font-size: 1.05rem;
        font-weight: 700;
        letter-spacing: 0.04em;
        color: #FFFFFF !important;
        margin: 0;
    }

    .nexus-brand-tagline {
        font-size: 0.78rem;
        color: #94A3B8 !important;
        margin-top: 0.35rem;
        line-height: 1.4;
    }

    .nexus-version-pill {
        display: inline-block;
        margin-top: 0.65rem;
        padding: 0.18rem 0.55rem;
        font-size: 0.7rem;
        font-weight: 600;
        border-radius: 999px;
        background: rgba(37, 99, 235, 0.2);
        border: 1px solid rgba(59, 130, 246, 0.35);
        color: #BFDBFE !important;
    }

    /* Page Header */
    .nexus-header {
        background: linear-gradient(135deg, #0F172A 0%, #172554 65%, #312E81 100%);
        color: #FFFFFF;
        padding: 1.75rem 2rem;
        border-radius: 14px;
        margin-bottom: 1.5rem;
        border: 1px solid rgba(255, 255, 255, 0.08);
        box-shadow: 0 8px 24px rgba(15, 23, 42, 0.08);
    }

    .nexus-header-top {
        display: flex;
        justify-content: space-between;
        align-items: center;
        gap: 1rem;
        flex-wrap: wrap;
    }

    .nexus-header h1 {
        font-size: 1.55rem;
        font-weight: 700;
        color: #FFFFFF;
        margin: 0;
        letter-spacing: -0.01em;
    }

    .nexus-header p {
        font-size: 0.92rem;
        color: #CBD5E1;
        margin: 0.45rem 0 0 0;
        line-height: 1.5;
    }

    /* Cards */
    .nexus-card {
        background-color: var(--nexus-white);
        border: 1px solid var(--nexus-slate-200);
        border-radius: 12px;
        padding: 1.25rem 1.35rem;
        margin-bottom: 1rem;
        box-shadow: 0 1px 3px rgba(15, 23, 42, 0.04);
        transition: border-color 0.15s ease, box-shadow 0.15s ease;
    }

    .nexus-card:hover {
        border-color: #CBD5E1;
        box-shadow: 0 4px 12px rgba(15, 23, 42, 0.06);
    }

    .nexus-metric-label {
        font-size: 0.74rem;
        font-weight: 600;
        text-transform: uppercase;
        letter-spacing: 0.06em;
        color: var(--nexus-slate-500);
        margin-bottom: 0.4rem;
    }

    .nexus-metric-value {
        font-size: 1.45rem;
        font-weight: 700;
        color: var(--nexus-navy-900);
        line-height: 1.2;
    }

    .nexus-metric-sub {
        font-size: 0.8rem;
        color: var(--nexus-slate-500);
        margin-top: 0.35rem;
    }

    .nexus-card-header {
        display: flex;
        justify-content: space-between;
        align-items: flex-start;
        gap: 0.75rem;
        margin-bottom: 0.55rem;
    }

    .nexus-card-title {
        font-size: 0.98rem;
        font-weight: 600;
        color: var(--nexus-navy-900);
        margin: 0;
    }

    .nexus-card-meta {
        font-size: 0.76rem;
        font-weight: 500;
        color: var(--nexus-slate-500);
        margin-top: 0.15rem;
    }

    .nexus-card-body {
        font-size: 0.87rem;
        color: var(--nexus-slate-700);
        line-height: 1.5;
        margin: 0;
    }

    /* Status Badges */
    .nexus-badge {
        display: inline-block;
        padding: 0.2rem 0.65rem;
        border-radius: 999px;
        font-size: 0.72rem;
        font-weight: 600;
        white-space: nowrap;
    }

    .badge-operational {
        background-color: var(--nexus-green-bg);
        color: var(--nexus-green-text);
        border: 1px solid #A7F3D0;
    }

    .badge-degraded {
        background-color: var(--nexus-amber-bg);
        color: var(--nexus-amber-text);
        border: 1px solid #FDE68A;
    }

    .badge-not-configured {
        background-color: var(--nexus-neutral-bg);
        color: var(--nexus-neutral-text);
        border: 1px solid #CBD5E1;
    }

    .badge-planned {
        background-color: var(--nexus-violet-bg);
        color: var(--nexus-violet-text);
        border: 1px solid #DDD6FE;
    }

    .badge-header-accent {
        background: rgba(124, 58, 237, 0.28);
        color: #EDE9FE;
        border: 1px solid rgba(167, 139, 250, 0.45);
    }

    /* Future Phase Notice Banner */
    .nexus-future-banner {
        background: linear-gradient(135deg, #FFFFFF 0%, #F5F3FF 100%);
        border: 1px solid #DDD6FE;
        border-left: 4px solid var(--nexus-violet);
        border-radius: 12px;
        padding: 1.4rem 1.5rem;
        margin-bottom: 1.25rem;
    }

    .nexus-future-label {
        display: inline-block;
        font-size: 0.72rem;
        font-weight: 700;
        letter-spacing: 0.07em;
        text-transform: uppercase;
        color: var(--nexus-violet-text);
        background-color: #EDE9FE;
        padding: 0.22rem 0.65rem;
        border-radius: 999px;
        margin-bottom: 0.7rem;
    }

    .nexus-future-title {
        font-size: 1.1rem;
        font-weight: 700;
        color: var(--nexus-navy-900);
        margin: 0 0 0.45rem 0;
    }

    .nexus-future-desc {
        font-size: 0.9rem;
        color: var(--nexus-slate-700);
        line-height: 1.6;
        margin: 0 0 0.85rem 0;
    }

    .nexus-list {
        margin: 0;
        padding-left: 1.2rem;
        color: var(--nexus-slate-700);
        font-size: 0.87rem;
        line-height: 1.65;
    }

    .nexus-section-title {
        font-size: 1.02rem;
        font-weight: 600;
        color: var(--nexus-navy-900);
        margin: 1.25rem 0 0.75rem 0;
        letter-spacing: -0.01em;
    }
</style>
"""


def inject_enterprise_styles() -> None:
    """Inject custom enterprise CSS into the active Streamlit page."""
    st.markdown(ENTERPRISE_CSS, unsafe_allow_html=True)
