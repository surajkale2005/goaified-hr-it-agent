"""Dashboard section views for NEXUS HR & IT (Phase 1)."""

from __future__ import annotations

import streamlit as st

from api.health import HealthReport, run_health_check
from config.settings import Settings
from frontend.components.ui_cards import (
    render_future_phase_banner,
    render_metric_row,
    render_page_header,
    render_policy_viewer,
    render_status_card,
)


def _render_config_warnings(settings: Settings) -> None:
    """Display graceful configuration notices when running with fallback defaults."""
    if settings.warnings:
        warning_lines = "\n".join(f"- {warning}" for warning in settings.warnings)
        st.warning(f"Configuration Notice (Non-Fatal):\n{warning_lines}")


def render_overview(settings: Settings, health: HealthReport) -> None:
    """Render the executive Overview section."""
    render_page_header(
        title=settings.app_name,
        subtitle=settings.app_tagline,
        badge_text=f"Phase 1 Foundation · v{settings.app_version}",
    )
    _render_config_warnings(settings)

    render_metric_row(
        [
            ("System Status", health.overall_status, f"Checked {health.checked_at_utc}"),
            (
                "Active Services",
                f"{health.operational_count} / {len(health.services)}",
                "Core Phase 1 modules operational",
            ),
            (
                "Future Modules",
                str(health.unconfigured_count),
                "Not configured in Phase 1",
            ),
            (
                "Environment",
                settings.app_env.capitalize(),
                f"Log level: {settings.log_level}",
            ),
        ]
    )

    st.markdown(
        '<div class="nexus-section-title">Platform Readiness Summary</div>',
        unsafe_allow_html=True,
    )
    cols = st.columns(2)
    for idx, service in enumerate(health.services):
        with cols[idx % 2]:
            render_status_card(
                title=service.name,
                category=service.category,
                status=service.status,
                phase=service.phase,
                details=service.details,
            )

    render_future_phase_banner(
        feature_name="End-to-End Agentic Workflows",
        target_phase="Phases 2 - 6",
        summary=(
            "Phase 1 establishes the modular repository, configuration layer, health diagnostics, "
            "enterprise UI shell, and demonstration policy documents. Autonomous AI reasoning, "
            "document retrieval, database tools, security guardrails, and voice capabilities are "
            "not active yet."
        ),
        planned_capabilities=[
            "Phase 2: LangGraph multi-step agent orchestration and LLM routing",
            "Phase 3: ChromaDB vector indexing and RAG policy retrieval",
            "Phase 4: PostgreSQL employee & ticket integration via MCP",
            "Phase 5: Prompt injection protection, PII redaction, and topic enforcement",
            "Phase 6: Voice input/output pipeline and Docker Compose deployment",
        ],
    )


def render_ai_helpdesk(settings: Settings) -> None:
    """Render the AI Helpdesk placeholder section."""
    render_page_header(
        title="AI Helpdesk",
        subtitle="Unified conversational triage for HR policy questions and IT service requests.",
        badge_text="Coming in future phases",
    )
    render_future_phase_banner(
        feature_name="LangGraph Helpdesk Agent & Security Guardrails",
        target_phase="Phase 2 & Phase 5",
        summary=(
            "Interactive AI chat and LLM orchestration are intentionally disabled in Phase 1. "
            "No LLM API keys are required or invoked during this foundation stage."
        ),
        planned_capabilities=[
            "Stateful LangGraph routing across HR Policy, IT Support, and Escalation nodes",
            "Prompt injection detection before messages reach the reasoning model",
            "Automatic PII redaction for SSNs, personal phone numbers, and credentials",
            "Strict HR/IT topic boundary enforcement to block off-topic requests",
            "Source-cited answers grounded in internal policy documents",
        ],
    )

    st.markdown(
        '<div class="nexus-section-title">Planned Request Pipeline</div>',
        unsafe_allow_html=True,
    )
    col1, col2 = st.columns(2)
    with col1:
        render_status_card(
            title="LLM Reasoning Engine",
            category="AI Orchestration",
            status="Not Configured",
            phase="Phase 2",
            details=(
                "API key detected in environment, but LangGraph orchestration is disabled in Phase 1."
                if settings.llm_configured
                else "LangGraph workflow nodes and LLM provider integration start in Phase 2."
            ),
        )
    with col2:
        render_status_card(
            title="Guardrail & Redaction Layer",
            category="Security",
            status="Planned",
            phase="Phase 5",
            details="Input sanitization and PII masking middleware scheduled for Phase 5.",
        )


def render_hr_policies(settings: Settings) -> None:
    """Render the HR Policies section with sample Phase 1 document preview."""
    render_page_header(
        title="HR Policies",
        subtitle="Centralized repository for leave, attendance, remote work, and onboarding guidelines.",
        badge_text="Sample Data Active · RAG Coming in Phase 3",
    )
    render_future_phase_banner(
        feature_name="Semantic Policy Search & RAG Q&A",
        target_phase="Phase 3",
        summary=(
            "ChromaDB embeddings and semantic retrieval are coming in future phases. "
            "In Phase 1, you can inspect the fictional demonstration HR policy document below."
        ),
        planned_capabilities=[
            "Document chunking and embedding ingestion into ChromaDB",
            "Cited policy snippet retrieval with section-level provenance",
            "Automated policy change re-indexing via scripts/",
        ],
    )
    render_policy_viewer(
        "Demonstration HR Policy Document",
        settings.hr_policy_path,
    )


def render_it_support(settings: Settings) -> None:
    """Render the IT Support section with sample Phase 1 document preview."""
    render_page_header(
        title="IT Support",
        subtitle="Hardware provisioning, access management, password standards, and security procedures.",
        badge_text="Sample Data Active · Automation Coming in Phase 3-4",
    )
    render_future_phase_banner(
        feature_name="Automated IT Troubleshooting & Ticket Triage",
        target_phase="Phase 3 & Phase 4",
        summary=(
            "Automated IT diagnostics, RAG-backed troubleshooting, and ticket creation are "
            "coming in future phases. Review the fictional demonstration IT policy below."
        ),
        planned_capabilities=[
            "RAG retrieval over IT security and device provisioning policies",
            "Guided hardware/software access request workflows",
            "Live IT ticket creation and status tracking via MCP tools",
        ],
    )
    render_policy_viewer(
        "Demonstration IT Policy Document",
        settings.it_policy_path,
    )


def render_employee_services(settings: Settings) -> None:
    """Render the Employee Services placeholder section."""
    render_page_header(
        title="Employee Services",
        subtitle="Self-service lookups for leave balances, assigned hardware, and open requests.",
        badge_text="Coming in future phases",
    )
    render_future_phase_banner(
        feature_name="PostgreSQL Integration via Model Context Protocol (MCP)",
        target_phase="Phase 4",
        summary=(
            "Direct employee record lookups and service mutations are coming in future phases. "
            "Database schemas and MCP tool endpoints are not active in Phase 1."
        ),
        planned_capabilities=[
            "Dedicated MCP server exposing typed HR and IT tools",
            "PostgreSQL persistence for employee profiles, leave balances, and IT tickets",
            "Role-scoped, audited read/write actions with PII protection",
        ],
    )
    render_status_card(
        title="PostgreSQL & MCP Server",
        category="Employee Data",
        status="Not Configured",
        phase="Phase 4",
        details=(
            "Connection string present in environment; integration starts in Phase 4."
            if settings.postgres_configured
            else "POSTGRES_DSN and MCP_SERVER_URL are not configured in Phase 1."
        ),
    )


def render_voice_assistant(settings: Settings) -> None:
    """Render the Voice Assistant placeholder section."""
    render_page_header(
        title="Voice Assistant",
        subtitle="Hands-free speech input and spoken helpdesk responses for employees.",
        badge_text="Coming in future phases",
    )
    render_future_phase_banner(
        feature_name="Voice Input & Output Pipeline",
        target_phase="Phase 6",
        summary=(
            "Audio capture, speech-to-text transcription, and text-to-speech synthesis are "
            "coming in future phases and are not active in Phase 1."
        ),
        planned_capabilities=[
            "Low-latency Speech-to-Text (STT) transcription for voice queries",
            "Natural Text-to-Speech (TTS) audio playback for helpdesk responses",
            "Unified security guardrails applied identically to voice transcripts",
        ],
    )
    render_status_card(
        title="Voice Assistant Pipeline",
        category="Multimodal",
        status="Not Configured",
        phase="Phase 6",
        details=(
            f"Provider set ({settings.voice_provider}); voice pipeline starts in Phase 6."
            if settings.voice_provider
            else "VOICE_PROVIDER is not configured in Phase 1."
        ),
    )


def render_system_status(settings: Settings, health: HealthReport) -> None:
    """Render live System Status, configuration diagnostics, and health check."""
    render_page_header(
        title="System Status",
        subtitle="Application health checks, configuration validation, and subsystem readiness.",
        badge_text=f"Overall: {health.overall_status}",
    )

    if st.button("Re-run Health Check", type="primary"):
        health = run_health_check(settings)

    _render_config_warnings(settings)

    render_metric_row(
        [
            ("Application", health.app_name, f"Version {health.app_version}"),
            ("Overall Health", health.overall_status, f"Checked {health.checked_at_utc}"),
            (
                ".env File",
                "Loaded" if settings.env_file_loaded else "Not Present",
                "Using defaults for unset vars",
            ),
            (
                "LLM API Keys",
                "Detected (Inactive)" if settings.llm_configured else "Not Configured",
                "Not required in Phase 1",
            ),
        ]
    )

    st.markdown(
        '<div class="nexus-section-title">Subsystem Diagnostics</div>',
        unsafe_allow_html=True,
    )
    for service in health.services:
        render_status_card(
            title=service.name,
            category=service.category,
            status=service.status,
            phase=service.phase,
            details=service.details,
        )

    with st.expander("Raw Health Check JSON Payload", expanded=False):
        st.json(health.to_dict())
