"""Tests for centralized configuration, logging, and missing env handling."""

from __future__ import annotations

import logging
from pathlib import Path

import pytest

from config.logging_config import configure_logging
from config.settings import (
    DEFAULT_APP_ENV,
    DEFAULT_APP_NAME,
    DEFAULT_LOG_LEVEL,
    ConfigurationError,
    load_settings,
    validate_required_env_vars,
)


def test_load_settings_with_complete_env() -> None:
    """Explicitly provided Phase 1 environment variables load with zero warnings."""
    env = {
        "APP_NAME": "NEXUS HR & IT",
        "APP_TAGLINE": "Intelligent Employee Support, Powered by AI.",
        "APP_VERSION": "0.1.0",
        "APP_ENV": "production",
        "LOG_LEVEL": "DEBUG",
    }
    settings = load_settings(strict=True, env_override=env)

    assert settings.app_name == "NEXUS HR & IT"
    assert settings.app_env == "production"
    assert settings.log_level == "DEBUG"
    assert settings.missing_required_vars == ()
    assert settings.warnings == ()
    assert settings.is_healthy_config is True
    assert settings.llm_configured is False


def test_missing_env_vars_graceful_fallback() -> None:
    """Non-strict loading handles missing variables with safe defaults and warnings."""
    settings = load_settings(strict=False, env_override={})

    assert settings.app_name == DEFAULT_APP_NAME
    assert settings.app_env == DEFAULT_APP_ENV
    assert settings.log_level == DEFAULT_LOG_LEVEL
    assert set(settings.missing_required_vars) == {"APP_NAME", "APP_ENV", "LOG_LEVEL"}
    assert len(settings.warnings) >= 1
    assert settings.is_healthy_config is False


def test_missing_env_vars_strict_raises_helpful_error() -> None:
    """Strict loading raises ConfigurationError listing missing variables."""
    with pytest.raises(ConfigurationError) as exc_info:
        load_settings(strict=True, env_override={"APP_NAME": "NEXUS HR & IT"})

    message = str(exc_info.value)
    assert "APP_ENV" in message
    assert "LOG_LEVEL" in message


def test_invalid_app_env_raises_configuration_error() -> None:
    """Invalid APP_ENV value fails validation with allowed values listed."""
    env = {
        "APP_NAME": "NEXUS HR & IT",
        "APP_ENV": "invalid_env",
        "LOG_LEVEL": "INFO",
    }
    with pytest.raises(ConfigurationError, match="Invalid APP_ENV"):
        load_settings(strict=True, env_override=env)


def test_invalid_log_level_raises_configuration_error() -> None:
    """Invalid LOG_LEVEL value fails validation with allowed values listed."""
    env = {
        "APP_NAME": "NEXUS HR & IT",
        "APP_ENV": "development",
        "LOG_LEVEL": "VERBOSE",
    }
    with pytest.raises(ConfigurationError, match="Invalid LOG_LEVEL"):
        load_settings(strict=True, env_override=env)


def test_validate_required_env_vars_treats_whitespace_as_missing() -> None:
    """Whitespace-only environment variables are treated as missing."""
    missing = validate_required_env_vars(
        env={"APP_NAME": "   ", "APP_ENV": "development", "LOG_LEVEL": "INFO"}
    )
    assert missing == ["APP_NAME"]


def test_load_settings_reads_dotenv_file(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """load_settings loads variables from a provided .env file using python-dotenv."""
    for key in ("APP_NAME", "APP_ENV", "LOG_LEVEL", "APP_TAGLINE", "APP_VERSION"):
        monkeypatch.delenv(key, raising=False)

    env_file = tmp_path / ".env"
    env_file.write_text(
        'APP_NAME="NEXUS Test"\nAPP_ENV="test"\nLOG_LEVEL="WARNING"\n',
        encoding="utf-8",
    )

    settings = load_settings(env_file=env_file, strict=True)
    assert settings.env_file_loaded is True
    assert settings.app_name == "NEXUS Test"
    assert settings.app_env == "test"
    assert settings.log_level == "WARNING"


def test_configure_logging_is_idempotent() -> None:
    """Repeated configure_logging calls do not duplicate the Nexus stream handler."""
    logger_first = configure_logging("INFO")
    root_handlers_before = sum(
        1 for h in logging.getLogger().handlers if getattr(h, "_nexus_handler", False)
    )
    logger_second = configure_logging("DEBUG")
    root_handlers_after = sum(
        1 for h in logging.getLogger().handlers if getattr(h, "_nexus_handler", False)
    )

    assert logger_first is logger_second
    assert root_handlers_before == 1
    assert root_handlers_after == 1


def test_unreadable_dotenv_handled_gracefully(tmp_path: Path) -> None:
    """Invalid UTF-8 in .env falls back gracefully in non-strict mode and fails in strict mode."""
    bad_env = tmp_path / ".env"
    bad_env.write_bytes(b"\xff\xfe\x00\x00invalid")

    non_strict = load_settings(env_file=bad_env, strict=False)
    assert any("Unable to read environment file" in w for w in non_strict.warnings)

    with pytest.raises(ConfigurationError, match="Unable to read environment file"):
        load_settings(env_file=bad_env, strict=True)

