"""Streamlit entry point for NEXUS HR & IT (Phase 1 Foundation)."""

from __future__ import annotations

import streamlit as st

from api.health import run_health_check
from config.logging_config import configure_logging
from config.settings import ConfigurationError, load_settings
from frontend.components.sidebar import render_sidebar
from frontend.styles import inject_enterprise_styles
from frontend.views import (
    render_ai_helpdesk,
    render_employee_services,
    render_hr_policies,
    render_it_support,
    render_overview,
    render_system_status,
    render_voice_assistant,
)


def main() -> None:
    """Initialize configuration, logging, health checks, and the Streamlit UI."""
    st.set_page_config(
        page_title="NEXUS HR & IT",
        page_icon=None,
        layout="wide",
        initial_sidebar_state="expanded",
    )

    inject_enterprise_styles()

    try:
        settings = load_settings(strict=False)
    except ConfigurationError as exc:
        st.error(f"Configuration Error: {exc}")
        st.info(
            "Check your .env file or environment variables (for example APP_ENV and LOG_LEVEL) "
            "against .env.example and restart the application."
        )
        st.stop()

    logger = configure_logging(settings.log_level)
    logger.debug("Rendering %s v%s (%s)", settings.app_name, settings.app_version, settings.app_env)

    health = run_health_check(settings)
    selected_section = render_sidebar(settings, health)

    if selected_section == "Overview":
        render_overview(settings, health)
    elif selected_section == "AI Helpdesk":
        render_ai_helpdesk(settings)
    elif selected_section == "HR Policies":
        render_hr_policies(settings)
    elif selected_section == "IT Support":
        render_it_support(settings)
    elif selected_section == "Employee Services":
        render_employee_services(settings)
    elif selected_section == "Voice Assistant":
        render_voice_assistant(settings)
    elif selected_section == "System Status":
        render_system_status(settings, health)


if __name__ == "__main__":
    main()
