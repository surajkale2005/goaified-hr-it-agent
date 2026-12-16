"""Centralized configuration management for NEXUS HR & IT.

Loads environment variables via python-dotenv, validates application and Phase 2
RAG/LLM settings, provides clear error messages for invalid or missing
configuration, and keeps secrets out of logs and UI outputs.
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
DEFAULT_CHROMA_DIR: Path = DATA_DIR / "chroma_db"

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

DEFAULT_GEMINI_MODEL = "gemini-2.5-flash"
DEFAULT_EMBEDDING_MODEL = "sentence-transformers/all-MiniLM-L6-v2"
DEFAULT_CHROMA_COLLECTION = "nexus_hr_it_policies"
DEFAULT_CHUNK_SIZE = 700
DEFAULT_CHUNK_OVERLAP = 100
DEFAULT_RAG_TOP_K = 4
DEFAULT_RAG_MAX_DISTANCE = 0.68
DEFAULT_MAX_UPLOAD_SIZE_MB = 5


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

    # Phase 2 RAG & Google Gemini settings (raw API key excluded from repr)
    gemini_api_key: str = field(default="", repr=False)
    gemini_configured: bool = False
    gemini_model: str = DEFAULT_GEMINI_MODEL
    embedding_model: str = DEFAULT_EMBEDDING_MODEL
    chroma_persist_dir: str = ""
    chroma_collection: str = DEFAULT_CHROMA_COLLECTION
    chunk_size: int = DEFAULT_CHUNK_SIZE
    chunk_overlap: int = DEFAULT_CHUNK_OVERLAP
    rag_top_k: int = DEFAULT_RAG_TOP_K
    rag_max_distance: float = DEFAULT_RAG_MAX_DISTANCE
    max_upload_size_mb: int = DEFAULT_MAX_UPLOAD_SIZE_MB

    # Future-phase configuration presence flags (never store or expose raw secrets in UI)
    openai_configured: bool = False
    anthropic_configured: bool = False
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
        return (
            self.gemini_configured
            or self.openai_configured
            or self.anthropic_configured
        )

    @property
    def resolved_chroma_dir(self) -> Path:
        """Return the active ChromaDB directory path, defaulting to data/chroma_db."""
        if self.chroma_persist_dir:
            candidate = Path(self.chroma_persist_dir)
            return candidate if candidate.is_absolute() else self.base_dir / candidate
        return DEFAULT_CHROMA_DIR


def _read_clean_var(source: Mapping[str, str], key: str) -> str:
    """Return a stripped environment variable value or empty string if unset."""
    return source.get(key, "").strip()


def _parse_int(
    source: Mapping[str, str],
    key: str,
    default: int,
    *,
    min_value: int,
) -> int:
    """Parse an integer environment variable with lower-bound validation."""
    raw = _read_clean_var(source, key)
    if not raw:
        return default
    try:
        value = int(raw)
    except ValueError as exc:
        raise ConfigurationError(
            f"Invalid integer value '{raw}' for {key}."
        ) from exc
    if value < min_value:
        raise ConfigurationError(
            f"Invalid {key} value '{value}'. Must be >= {min_value}."
        )
    return value


def _parse_float(
    source: Mapping[str, str],
    key: str,
    default: float,
    *,
    min_value: float,
) -> float:
    """Parse a float environment variable with lower-bound validation."""
    raw = _read_clean_var(source, key)
    if not raw:
        return default
    try:
        value = float(raw)
    except ValueError as exc:
        raise ConfigurationError(
            f"Invalid float value '{raw}' for {key}."
        ) from exc
    if value < min_value:
        raise ConfigurationError(
            f"Invalid {key} value '{value}'. Must be >= {min_value}."
        )
    return value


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
    back to safe defaults and record helpful warning messages so the dashboard
    can surface configuration status gracefully.

    In strict mode, missing required variables or invalid values raise
    ``ConfigurationError`` with actionable details.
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
            "Using fallback defaults."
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

    chunk_size = _parse_int(source, "CHUNK_SIZE", DEFAULT_CHUNK_SIZE, min_value=50)
    chunk_overlap = _parse_int(
        source, "CHUNK_OVERLAP", DEFAULT_CHUNK_OVERLAP, min_value=0
    )
    if chunk_overlap >= chunk_size:
        raise ConfigurationError(
            f"CHUNK_OVERLAP ({chunk_overlap}) must be smaller than CHUNK_SIZE ({chunk_size})."
        )

    rag_top_k = _parse_int(source, "RAG_TOP_K", DEFAULT_RAG_TOP_K, min_value=1)
    rag_max_distance = _parse_float(
        source, "RAG_MAX_DISTANCE", DEFAULT_RAG_MAX_DISTANCE, min_value=0.0
    )
    max_upload_size_mb = _parse_int(
        source, "MAX_UPLOAD_SIZE_MB", DEFAULT_MAX_UPLOAD_SIZE_MB, min_value=1
    )

    if not env_file_loaded and env_override is None and not env_file_exists:
        warnings.append(
            "No .env file found at project root. Running with built-in defaults."
        )

    gemini_key = _read_clean_var(source, "GEMINI_API_KEY")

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
        gemini_api_key=gemini_key,
        gemini_configured=bool(gemini_key),
        gemini_model=_read_clean_var(source, "GEMINI_MODEL") or DEFAULT_GEMINI_MODEL,
        embedding_model=_read_clean_var(source, "EMBEDDING_MODEL")
        or DEFAULT_EMBEDDING_MODEL,
        chroma_persist_dir=_read_clean_var(source, "CHROMA_PERSIST_DIR"),
        chroma_collection=_read_clean_var(source, "CHROMA_COLLECTION")
        or DEFAULT_CHROMA_COLLECTION,
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
        rag_top_k=rag_top_k,
        rag_max_distance=rag_max_distance,
        max_upload_size_mb=max_upload_size_mb,
        openai_configured=bool(_read_clean_var(source, "OPENAI_API_KEY")),
        anthropic_configured=bool(_read_clean_var(source, "ANTHROPIC_API_KEY")),
        postgres_configured=bool(_read_clean_var(source, "POSTGRES_DSN")),
        mcp_server_url=_read_clean_var(source, "MCP_SERVER_URL"),
        voice_provider=_read_clean_var(source, "VOICE_PROVIDER"),
    )
