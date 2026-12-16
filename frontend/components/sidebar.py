"""Sidebar navigation component for NEXUS HR & IT."""

from __future__ import annotations

import html

import streamlit as st

from api.health import HealthReport
from config.settings import Settings

NAV_SECTIONS: tuple[str, ...] = (
    "Overview",
    "AI Helpdesk",
    "HR Policies",
    "IT Support",
    "Employee Services",
    "Voice Assistant",
    "System Status",
)


def render_sidebar(settings: Settings, health: HealthReport) -> str:
    """Render the dark-navy enterprise navigation sidebar.

    Args:
        settings: Active centralized settings.
        health: Latest application health report.

    Returns:
        The currently selected dashboard section name.
    """
    with st.sidebar:
        st.markdown(
            f"""
            <div class="nexus-brand">
                <div class="nexus-brand-title">
                    <span class="nexus-brand-mark"></span>{html.escape(settings.app_name)}
                </div>
                <div class="nexus-brand-tagline">{html.escape(settings.app_tagline)}</div>
                <span class="nexus-version-pill">
                    v{html.escape(settings.app_version)} &middot; {html.escape(settings.app_env.upper())}
                </span>
            </div>
            """,
            unsafe_allow_html=True,
        )

        selected = st.radio(
            "Workspace Navigation",
            options=list(NAV_SECTIONS),
            index=0,
            key="nexus_nav_section",
        )

        st.markdown("---")
        st.caption("Phase 1 Foundation")
        st.markdown(
            f"""
            <div style="font-size: 0.8rem; color: #CBD5E1; line-height: 1.6;">
                <div><strong>Health:</strong> {html.escape(health.overall_status)}</div>
                <div><strong>Core Ready:</strong> {health.operational_count} / {len(health.services)}</div>
                <div><strong>Future Modules:</strong> {health.unconfigured_count} Pending</div>
            </div>
            """,
            unsafe_allow_html=True,
        )

    return selected
