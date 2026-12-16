"""Language detection shared by the agent and the ingestion pipeline."""

from __future__ import annotations

from app.core.text import detect_language


def test_detects_arabic() -> None:
    assert detect_language("مرحبا بك في الشركة") == "ar"


def test_detects_english() -> None:
    assert detect_language("Welcome to the company handbook") == "en"
