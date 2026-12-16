"""Paths and small helpers shared by the ml_pipeline scripts."""

from __future__ import annotations

import os
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
GOLDEN = ROOT / "tests" / "golden_dataset.json"


def atomic_write_text(path: Path, content: str, encoding: str = "utf-8") -> None:
    """Write via a temp file in the same directory, then rename, so a crash never leaves a partial file."""
    tmp = path.with_suffix(f"{path.suffix}.tmp")
    tmp.write_text(content, encoding=encoding)
    os.replace(tmp, path)
