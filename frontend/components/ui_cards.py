"""Reusable UI card and banner components for NEXUS HR & IT."""

from __future__ import annotations

import html
from pathlib import Path
from typing import Sequence

import streamlit as st

_STATUS_BADGE_CLASS: dict[str, str] = {
    "Operational": "badge-operational",
    "Healthy": "badge-operational",
    "Degraded": "badge-degraded",
    "Not Configured": "badge-not-configured",
    "Planned": "badge-planned",
}


def render_page_header(
    title: str,
    subtitle: str,
    badge_text: str | None = None,
) -> None:
    """Render a dark-navy enterprise header banner for the active dashboard section."""
    safe_title = html.escape(title)
    safe_subtitle = html.escape(subtitle)
    badge_html = (
        f'<span class="nexus-badge badge-header-accent">{html.escape(badge_text)}</span>'
        if badge_text
        else ""
    )

    st.markdown(
        f"""
        <div class="nexus-header">
            <div class="nexus-header-top">
                <h1>{safe_title}</h1>
                {badge_html}
            </div>
            <p>{safe_subtitle}</p>
        </div>
        """,
        unsafe_allow_html=True,
    )


def render_metric_row(metrics: Sequence[tuple[str, str, str]]) -> None:
    """Render a responsive row of enterprise KPI/status cards.

    Args:
        metrics: Sequence of ``(label, value, subtext)`` tuples.
    """
    if not metrics:
        return
    columns = st.columns(len(metrics))
    for col, (label, value, subtext) in zip(columns, metrics):
        with col:
            st.markdown(
                f"""
                <div class="nexus-card">
                    <div class="nexus-metric-label">{html.escape(label)}</div>
                    <div class="nexus-metric-value">{html.escape(value)}</div>
                    <div class="nexus-metric-sub">{html.escape(subtext)}</div>
                </div>
                """,
                unsafe_allow_html=True,
            )


def render_status_card(
    title: str,
    category: str,
    status: str,
    phase: str,
    details: str,
) -> None:
    """Render a service status card with a color-coded readiness pill."""
    badge_class = _STATUS_BADGE_CLASS.get(status, "badge-not-configured")
    st.markdown(
        f"""
        <div class="nexus-card">
            <div class="nexus-card-header">
                <div>
                    <div class="nexus-card-title">{html.escape(title)}</div>
                    <div class="nexus-card-meta">{html.escape(category)} &middot; {html.escape(phase)}</div>
                </div>
                <span class="nexus-badge {badge_class}">{html.escape(status)}</span>
            </div>
            <p class="nexus-card-body">{html.escape(details)}</p>
        </div>
        """,
        unsafe_allow_html=True,
    )


def render_future_phase_banner(
    feature_name: str,
    target_phase: str,
    summary: str,
    planned_capabilities: Sequence[str],
) -> None:
    """Render an explicit 'Coming in future phases' notice card."""
    items_html = "".join(
        f"<li>{html.escape(item)}</li>" for item in planned_capabilities
    )
    st.markdown(
        f"""
        <div class="nexus-future-banner">
            <div class="nexus-future-label">Coming in future phases &middot; {html.escape(target_phase)}</div>
            <div class="nexus-future-title">{html.escape(feature_name)}</div>
            <p class="nexus-future-desc">{html.escape(summary)}</p>
            <ul class="nexus-list">{items_html}</ul>
        </div>
        """,
        unsafe_allow_html=True,
    )


def render_policy_viewer(section_title: str, policy_path: Path) -> None:
    """Safely render a demonstration policy text file in a structured container."""
    st.markdown(
        f'<div class="nexus-section-title">{html.escape(section_title)}</div>',
        unsafe_allow_html=True,
    )
    if not policy_path.is_file():
        st.warning(
            f"Sample policy file not found at `{policy_path}`. "
            "Ensure Phase 1 sample documents are present."
        )
        return

    try:
        content = policy_path.read_text(encoding="utf-8")
    except (OSError, UnicodeDecodeError) as exc:
        st.error(f"Unable to read policy document `{policy_path.name}`: {exc}")
        return

    st.caption(f"Source file: {policy_path.name} (Fictional Demonstration Data)")
    with st.expander("View Full Policy Document", expanded=True):
        st.text(content)
