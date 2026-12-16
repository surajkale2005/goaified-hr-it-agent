"""Tests for application health diagnostics and Streamlit app rendering."""

from __future__ import annotations

import json
from dataclasses import replace
from pathlib import Path

import pytest

from api.health import run_health_check
from config.settings import BASE_DIR, load_settings


def test_health_check_reports_healthy_with_valid_config() -> None:
    """Health check returns Healthy and marks Phase 1 services Operational."""
    settings = load_settings(
        strict=True,
        env_override={
            "APP_NAME": "NEXUS HR & IT",
            "APP_ENV": "test",
            "LOG_LEVEL": "INFO",
        },
    )
    report = run_health_check(settings)

    assert report.app_name == "NEXUS HR & IT"
    assert report.overall_status == "Healthy"
    assert report.operational_count == 3
    assert report.unconfigured_count == 5

    status_by_name = {service.name: service.status for service in report.services}
    assert status_by_name["Frontend Dashboard"] == "Operational"
    assert status_by_name["Configuration Manager"] == "Operational"
    assert status_by_name["Policy Knowledge Assets"] == "Operational"
    assert status_by_name["LangGraph Agent Orchestrator"] == "Not Configured"
    assert status_by_name["ChromaDB RAG Pipeline"] == "Not Configured"
    assert status_by_name["PostgreSQL & MCP Server"] == "Not Configured"
    assert status_by_name["AI Security & Guardrails"] == "Planned"
    assert status_by_name["Voice Assistant Pipeline"] == "Not Configured"


def test_health_check_handles_missing_env_gracefully() -> None:
    """Missing env vars degrade Configuration Manager and overall status without crashing."""
    settings = load_settings(strict=False, env_override={})
    report = run_health_check(settings)

    assert report.overall_status == "Degraded"
    status_by_name = {service.name: service.status for service in report.services}
    assert status_by_name["Configuration Manager"] == "Degraded"
    assert len(report.config_warnings) >= 1


def test_health_check_degrades_when_policy_files_missing_or_empty(tmp_path: Path) -> None:
    """Missing or empty policy files cause overall health to report Degraded."""
    base_settings = load_settings(
        strict=True,
        env_override={
            "APP_NAME": "NEXUS HR & IT",
            "APP_ENV": "test",
            "LOG_LEVEL": "INFO",
        },
    )
    empty_hr = tmp_path / "empty_hr.txt"
    empty_hr.write_text("", encoding="utf-8")

    missing_policy_settings = replace(
        base_settings,
        hr_policy_path=empty_hr,
        it_policy_path=tmp_path / "missing_it.txt",
    )
    report = run_health_check(missing_policy_settings)

    assert report.overall_status == "Degraded"
    status_by_name = {service.name: service.status for service in report.services}
    assert status_by_name["Policy Knowledge Assets"] == "Degraded"


def test_health_report_to_dict_is_json_serializable_and_masks_secrets() -> None:
    """to_dict() serializes cleanly and never exposes raw secret credentials."""
    fake_secret_key = "sk-test-secret-do-not-expose"
    fake_dsn = "postgresql://user:supersecretpassword@localhost:5432/nexus"
    settings = load_settings(
        strict=True,
        env_override={
            "APP_NAME": "NEXUS HR & IT",
            "APP_ENV": "test",
            "LOG_LEVEL": "INFO",
            "OPENAI_API_KEY": fake_secret_key,
            "POSTGRES_DSN": fake_dsn,
            "MCP_SERVER_URL": "http://localhost:8001",
        },
    )
    report = run_health_check(settings)
    serialized = json.dumps(report.to_dict())

    assert fake_secret_key not in serialized
    assert "supersecretpassword" not in serialized
    assert "PostgreSQL DSN and MCP URL (http://localhost:8001) detected" in serialized


def test_streamlit_app_renders_all_navigation_sections(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify app.py starts cleanly, renders all 7 sections, and never leaks secrets."""
    from streamlit.testing.v1 import AppTest

    fake_secret_key = "sk-test-ui-secret-do-not-leak"
    monkeypatch.setenv("OPENAI_API_KEY", fake_secret_key)

    at = AppTest.from_file(str(BASE_DIR / "app.py"), default_timeout=15)
    at.run()
    assert not at.exception

    nav = at.sidebar.radio[0]
    expected_sections = [
        "Overview",
        "AI Helpdesk",
        "HR Policies",
        "IT Support",
        "Employee Services",
        "Voice Assistant",
        "System Status",
    ]
    assert list(nav.options) == expected_sections

    for section in expected_sections:
        nav.set_value(section).run()
        assert not at.exception, f"Section '{section}' raised an exception"
        all_markdown = "\n".join(m.value for m in at.markdown)
        assert fake_secret_key not in all_markdown
