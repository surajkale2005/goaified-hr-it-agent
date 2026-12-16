"""Application logging configuration for NEXUS HR & IT."""

from __future__ import annotations

import logging
import sys

LOG_FORMAT = "%(asctime)s | %(levelname)-8s | %(name)s | %(message)s"
DATE_FORMAT = "%Y-%m-%d %H:%M:%S"


def configure_logging(level: str = "INFO") -> logging.Logger:
    """Configure root logging with a consistent enterprise format.

    Idempotent across Streamlit script reruns so log lines are not duplicated.

    Args:
        level: Standard Python logging level name (e.g., ``INFO``, ``DEBUG``).

    Returns:
        Configured application logger instance.
    """
    numeric_level = getattr(logging, level.upper(), None)
    if not isinstance(numeric_level, int):
        numeric_level = logging.INFO

    root_logger = logging.getLogger()
    root_logger.setLevel(numeric_level)

    # Avoid attaching duplicate stream handlers during Streamlit reruns.
    if not any(
        getattr(handler, "_nexus_handler", False) for handler in root_logger.handlers
    ):
        stream_handler = logging.StreamHandler(sys.stdout)
        stream_handler.setLevel(numeric_level)
        stream_handler.setFormatter(logging.Formatter(LOG_FORMAT, datefmt=DATE_FORMAT))
        stream_handler._nexus_handler = True  # type: ignore[attr-defined]
        root_logger.addHandler(stream_handler)
    else:
        for handler in root_logger.handlers:
            if getattr(handler, "_nexus_handler", False):
                handler.setLevel(numeric_level)

    app_logger = logging.getLogger("nexus")
    app_logger.setLevel(numeric_level)
    return app_logger
