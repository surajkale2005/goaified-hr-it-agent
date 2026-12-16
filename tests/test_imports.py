"""Tests verifying all Phase 1 project packages and modules import cleanly."""

from __future__ import annotations

import importlib

import pytest

MODULES_TO_IMPORT: tuple[str, ...] = (
    "app",
    "config",
    "config.settings",
    "config.logging_config",
    "api",
    "api.health",
    "frontend",
    "frontend.styles",
    "frontend.views",
    "frontend.components",
    "frontend.components.sidebar",
    "frontend.components.ui_cards",
    "agent",
    "agent.nodes",
    "agent.prompts",
    "rag",
    "mcp_server",
    "mcp_server.tools",
    "database",
    "security",
    "voice",
    "integrations",
)


@pytest.mark.parametrize("module_name", MODULES_TO_IMPORT)
def test_project_module_imports(module_name: str) -> None:
    """Every Phase 1 package and module imports without syntax or import errors."""
    imported = importlib.import_module(module_name)
    assert imported is not None
