"""Application health check and service readiness reporting for Phase 1."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Literal

from config.settings import Settings, load_settings

ServiceState = Literal["Operational", "Degraded", "Not Configured", "Planned"]


@dataclass(frozen=True)
class ServiceStatus:
    """Represents the readiness and phase state of a platform subsystem."""

    name: str
    category: str
    status: ServiceState
    phase: str
    details: str


@dataclass(frozen=True)
class HealthReport:
    """Aggregated system health report for NEXUS HR & IT."""

    app_name: str
    app_version: str
    environment: str
    overall_status: Literal["Healthy", "Degraded"]
    checked_at_utc: str
    config_warnings: tuple[str, ...]
    services: tuple[ServiceStatus, ...]

    @property
    def operational_count(self) -> int:
        """Count services currently in Operational state."""
        return sum(1 for service in self.services if service.status == "Operational")

    @property
    def unconfigured_count(self) -> int:
        """Count services in Not Configured or Planned states."""
        return sum(
            1
            for service in self.services
            if service.status in {"Not Configured", "Planned"}
        )

    def to_dict(self) -> dict[str, object]:
        """Serialize the health report to a JSON-compatible dictionary."""
        return asdict(self)


def _is_readable_nonempty_file(path: Path) -> bool:
    """Return True if path is an existing, readable, non-empty file."""
    try:
        return path.is_file() and path.stat().st_size > 0
    except OSError:
        return False


def _format_employee_data_detail(settings: Settings) -> str:
    """Build a non-secret status description for PostgreSQL and MCP settings."""
    has_pg = settings.postgres_configured
    has_mcp = bool(settings.mcp_server_url)

    if has_pg and has_mcp:
        return (
            f"PostgreSQL DSN and MCP URL ({settings.mcp_server_url}) detected; "
            "database & MCP integration starts in Phase 4."
        )
    if has_pg:
        return "PostgreSQL DSN detected; MCP server URL not configured (Phase 4)."
    if has_mcp:
        return (
            f"MCP URL set ({settings.mcp_server_url}); PostgreSQL DSN not configured (Phase 4)."
        )
    return "PostgreSQL DSN and MCP server not configured. Scheduled for Phase 4."


def run_health_check(settings: Settings | None = None) -> HealthReport:
    """Evaluate Phase 1 application health and future-phase service status.

    Args:
        settings: Optional pre-loaded ``Settings`` object. When omitted, loads
            settings in non-strict mode so missing config is handled gracefully.

    Returns:
        ``HealthReport`` detailing core readiness, policy assets, and unconfigured
        future-phase modules.
    """
    active_settings = settings if settings is not None else load_settings(strict=False)

    hr_ready = _is_readable_nonempty_file(active_settings.hr_policy_path)
    it_ready = _is_readable_nonempty_file(active_settings.it_policy_path)
    policies_ready = hr_ready and it_ready

    config_status: ServiceState = (
        "Operational" if not active_settings.missing_required_vars else "Degraded"
    )
    config_detail = (
        "Environment settings validated."
        if config_status == "Operational"
        else f"Using fallback defaults for: {', '.join(active_settings.missing_required_vars)}."
    )

    policy_status: ServiceState = "Operational" if policies_ready else "Degraded"
    policy_detail = (
        "Demonstration HR and IT policy documents available."
        if policies_ready
        else "One or more sample policy files are missing or empty in data/policies/."
    )

    llm_status: ServiceState = (
        "Operational" if active_settings.gemini_configured else "Not Configured"
    )
    llm_detail = (
        f"Google Gemini ({active_settings.gemini_model}) configured for LangGraph agent."
        if active_settings.gemini_configured
        else "GEMINI_API_KEY not configured in environment."
    )

    chroma_status: ServiceState = (
        "Operational" if active_settings.chroma_persist_dir else "Not Configured"
    )
    chroma_detail = (
        f"ChromaDB configured at '{active_settings.chroma_persist_dir}' (collection: {active_settings.chroma_collection})."
        if active_settings.chroma_persist_dir
        else "CHROMA_PERSIST_DIR not set; defaults to data/chroma_db when initialized."
    )

    voice_detail = (
        f"Provider set ({active_settings.voice_provider}); voice pipeline starts in Phase 6."
        if active_settings.voice_provider
        else "Voice STT/TTS not configured. Scheduled for Phase 6."
    )

    services: tuple[ServiceStatus, ...] = (
        ServiceStatus(
            name="Frontend Dashboard",
            category="Core UI",
            status="Operational",
            phase="Phase 1",
            details="Streamlit enterprise shell active.",
        ),
        ServiceStatus(
            name="Configuration Manager",
            category="Core Platform",
            status=config_status,
            phase="Phase 1",
            details=config_detail,
        ),
        ServiceStatus(
            name="Policy Knowledge Assets",
            category="Data",
            status=policy_status,
            phase="Phase 1",
            details=policy_detail,
        ),
        ServiceStatus(
            name="LangGraph Agent Orchestrator",
            category="AI Orchestration",
            status=llm_status,
            phase="Phase 2",
            details=llm_detail,
        ),
        ServiceStatus(
            name="ChromaDB RAG Pipeline",
            category="Retrieval",
            status=chroma_status,
            phase="Phase 2",
            details=chroma_detail,
        ),
        ServiceStatus(
            name="PostgreSQL & MCP Server",
            category="Employee Data",
            status="Not Configured",
            phase="Phase 4",
            details=_format_employee_data_detail(active_settings),
        ),
        ServiceStatus(
            name="AI Security & Guardrails",
            category="Security",
            status="Planned",
            phase="Phase 5",
            details="Prompt injection defense, PII redaction, and topic filtering planned.",
        ),
        ServiceStatus(
            name="Voice Assistant Pipeline",
            category="Multimodal",
            status="Not Configured",
            phase="Phase 6",
            details=voice_detail,
        ),
    )

    overall_status: Literal["Healthy", "Degraded"] = (
        "Healthy"
        if (policies_ready and config_status == "Operational")
        else "Degraded"
    )

    return HealthReport(
        app_name=active_settings.app_name,
        app_version=active_settings.app_version,
        environment=active_settings.app_env,
        overall_status=overall_status,
        checked_at_utc=datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S UTC"),
        config_warnings=active_settings.warnings,
        services=services,
    )
