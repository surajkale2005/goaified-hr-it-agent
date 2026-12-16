"""Centralized configuration management for NEXUS HR & IT.

Loads environment variables via python-dotenv, validates Phase 1 settings,
provides clear error messages for invalid or missing configuration, and
keeps future-phase service credentials optional in Phase 1.
"""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path
from typing import Mapping

from dotenv import load_dotenv

BASE_DIR: Path = Path(__file__).resolve().parent.parent
DATA_DIR: Path = BASE_DIR / "data"
POLICIES_DIR: Path = DATA_DIR / "policies"

VALID_ENVIRONMENTS: frozenset[str] = frozenset(
    {"development", "staging", "production", "test"}
)
VALID_LOG_LEVELS: frozenset[str] = frozenset(
    {"DEBUG", "INFO", "WARNING", "ERROR", "CRITICAL"}
)
REQUIRED_PHASE_1_VARS: tuple[str, ...] = ("APP_NAME", "APP_ENV", "LOG_LEVEL")

DEFAULT_APP_NAME = "NEXUS HR & IT"
DEFAULT_APP_TAGLINE = "Intelligent Employee Support, Powered by AI."
DEFAULT_APP_VERSION = "0.1.0"
DEFAULT_APP_ENV = "development"
DEFAULT_LOG_LEVEL = "INFO"


class ConfigurationError(ValueError):
    """Raised when required application configuration is missing or invalid."""


@dataclass(frozen=True)
class Settings:
    """Immutable container for application configuration settings."""

    app_name: str
    app_tagline: str
    app_version: str
    app_env: str
    log_level: str
    base_dir: Path
    policies_dir: Path
    hr_policy_path: Path
    it_policy_path: Path
    env_file_loaded: bool
    missing_required_vars: tuple[str, ...] = field(default_factory=tuple)
    warnings: tuple[str, ...] = field(default_factory=tuple)

    # Future-phase configuration presence flags (never store or expose raw secrets in UI)
    openai_configured: bool = False
    anthropic_configured: bool = False
    chroma_persist_dir: str = ""
    postgres_configured: bool = False
    mcp_server_url: str = ""
    voice_provider: str = ""

    @property
    def is_healthy_config(self) -> bool:
        """Return True when all required Phase 1 variables are explicitly set without warnings."""
        return len(self.missing_required_vars) == 0 and len(self.warnings) == 0

    @property
    def llm_configured(self) -> bool:
        """Return True if at least one LLM provider key is present in the environment."""
        return self.openai_configured or self.anthropic_configured


def _read_clean_var(source: Mapping[str, str], key: str) -> str:
    """Return a stripped environment variable value or empty string if unset."""
    return source.get(key, "").strip()


def validate_required_env_vars(
    env: Mapping[str, str] | None = None,
    required_vars: tuple[str, ...] = REQUIRED_PHASE_1_VARS,
) -> list[str]:
    """Check which required environment variables are missing or blank.

    Args:
        env: Optional mapping to inspect instead of ``os.environ``.
        required_vars: Variable names required for validated startup.

    Returns:
        List of missing or empty variable names.
    """
    source = os.environ if env is None else env
    return [var for var in required_vars if not _read_clean_var(source, var)]


def load_settings(
    env_file: Path | str | None = None,
    *,
    strict: bool = False,
    env_override: Mapping[str, str] | None = None,
) -> Settings:
    """Load, validate, and return centralized application settings.

    In non-strict mode (default for UI startup), missing required variables fall
    back to safe Phase 1 defaults and record helpful warning messages so the
    dashboard can surface configuration status gracefully.

    In strict mode, missing required variables or invalid values raise
    ``ConfigurationError`` with actionable details.

    Args:
        env_file: Optional path to a ``.env`` file. Defaults to ``BASE_DIR / '.env'``.
        strict: When True, raise ``ConfigurationError`` on missing required vars.
        env_override: Optional mapping used instead of ``os.environ`` (useful in tests).

    Returns:
        Populated ``Settings`` instance.

    Raises:
        ConfigurationError: If ``strict=True`` and required variables are missing,
            or if configured values such as ``APP_ENV`` or ``LOG_LEVEL`` are invalid.
    """
    target_env_file = Path(env_file) if env_file is not None else BASE_DIR / ".env"
    env_file_loaded = False
    warnings: list[str] = []

    if env_override is None:
        try:
            env_file_exists = target_env_file.is_file()
            if env_file_exists:
                env_file_loaded = bool(
                    load_dotenv(dotenv_path=target_env_file, override=False)
                )
        except (OSError, UnicodeDecodeError) as exc:
            error_msg = (
                f"Unable to read environment file '{target_env_file.name}': {exc}"
            )
            if strict:
                raise ConfigurationError(error_msg) from exc
            warnings.append(error_msg)
            env_file_exists = False
        source: Mapping[str, str] = os.environ
    else:
        env_file_exists = False
        source = env_override

    missing_vars = validate_required_env_vars(source, REQUIRED_PHASE_1_VARS)

    if missing_vars:
        missing_str = ", ".join(missing_vars)
        msg = (
            f"Missing required environment variable(s): {missing_str}. "
            "Copy .env.example to .env and set these values for explicit configuration. "
            "Using Phase 1 fallback defaults."
        )
        if strict:
            raise ConfigurationError(
                f"Missing required environment variable(s): {missing_str}. "
                "Please set them in your environment or .env file."
            )
        warnings.append(msg)

    app_name = _read_clean_var(source, "APP_NAME") or DEFAULT_APP_NAME
    app_tagline = _read_clean_var(source, "APP_TAGLINE") or DEFAULT_APP_TAGLINE
    app_version = _read_clean_var(source, "APP_VERSION") or DEFAULT_APP_VERSION

    raw_app_env = (_read_clean_var(source, "APP_ENV") or DEFAULT_APP_ENV).lower()
    if raw_app_env not in VALID_ENVIRONMENTS:
        allowed_envs = ", ".join(sorted(VALID_ENVIRONMENTS))
        raise ConfigurationError(
            f"Invalid APP_ENV value '{raw_app_env}'. Allowed values: {allowed_envs}."
        )

    raw_log_level = (_read_clean_var(source, "LOG_LEVEL") or DEFAULT_LOG_LEVEL).upper()
    if raw_log_level not in VALID_LOG_LEVELS:
        allowed_levels = ", ".join(sorted(VALID_LOG_LEVELS))
        raise ConfigurationError(
            f"Invalid LOG_LEVEL value '{raw_log_level}'. Allowed values: {allowed_levels}."
        )

    if not env_file_loaded and env_override is None and not env_file_exists:
        warnings.append(
            "No .env file found at project root. Running with built-in Phase 1 defaults."
        )

    return Settings(
        app_name=app_name,
        app_tagline=app_tagline,
        app_version=app_version,
        app_env=raw_app_env,
        log_level=raw_log_level,
        base_dir=BASE_DIR,
        policies_dir=POLICIES_DIR,
        hr_policy_path=POLICIES_DIR / "hr_policy.txt",
        it_policy_path=POLICIES_DIR / "it_policy.txt",
        env_file_loaded=env_file_loaded,
        missing_required_vars=tuple(missing_vars),
        warnings=tuple(warnings),
        openai_configured=bool(_read_clean_var(source, "OPENAI_API_KEY")),
        anthropic_configured=bool(_read_clean_var(source, "ANTHROPIC_API_KEY")),
        chroma_persist_dir=_read_clean_var(source, "CHROMA_PERSIST_DIR"),
        postgres_configured=bool(_read_clean_var(source, "POSTGRES_DSN")),
        mcp_server_url=_read_clean_var(source, "MCP_SERVER_URL"),
        voice_provider=_read_clean_var(source, "VOICE_PROVIDER"),
    )
