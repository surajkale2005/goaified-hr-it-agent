"""Tests verifying sample fictional HR and IT policy documents exist and cover required topics."""

from __future__ import annotations

from config.settings import POLICIES_DIR


def test_hr_policy_document_exists_and_contains_required_sections() -> None:
    """HR sample policy exists, is labeled fictional, and covers core topics."""
    hr_path = POLICIES_DIR / "hr_policy.txt"
    assert hr_path.is_file(), f"Missing HR policy file at {hr_path}"

    content = hr_path.read_text(encoding="utf-8")
    assert len(content.strip()) > 0
    assert "FICTIONAL DEMONSTRATION DATA" in content
    for section in (
        "ANNUAL LEAVE",
        "SICK LEAVE",
        "WORK FROM HOME",
        "ATTENDANCE",
        "ONBOARDING",
    ):
        assert section in content.upper()


def test_it_policy_document_exists_and_contains_required_sections() -> None:
    """IT sample policy exists, is labeled fictional, and covers core topics."""
    it_path = POLICIES_DIR / "it_policy.txt"
    assert it_path.is_file(), f"Missing IT policy file at {it_path}"

    content = it_path.read_text(encoding="utf-8")
    assert len(content.strip()) > 0
    assert "FICTIONAL DEMONSTRATION DATA" in content
    for section in (
        "PASSWORD",
        "LAPTOP ALLOCATION",
        "SOFTWARE ACCESS",
        "IT SUPPORT REQUESTS",
        "DATA SECURITY",
    ):
        assert section in content.upper()
