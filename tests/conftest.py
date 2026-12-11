"""Pytest configuration for Caliper-eval."""

from __future__ import annotations

import pytest


def pytest_configure(config: pytest.Config) -> None:
    """Register custom markers used by behavioral CI tests."""
    config.addinivalue_line(
        "markers",
        "live: live LLM behavioral tests requiring PRIMARY_API_KEY",
    )
