"""Tiny text helpers shared by the agent and the ingestion pipeline."""

from __future__ import annotations

import re

_ARABIC = re.compile(r"[؀-ۿ]")
_LATIN = re.compile(r"[A-Za-z]")


def detect_language(text: str) -> str:
    return "ar" if len(_ARABIC.findall(text)) > len(_LATIN.findall(text)) else "en"
