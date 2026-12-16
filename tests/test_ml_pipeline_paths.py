"""Paths and the atomic-write helper shared by the ml_pipeline scripts."""

from __future__ import annotations

from ml_pipeline._paths import GOLDEN, ROOT, atomic_write_text


def test_paths_point_at_the_repo() -> None:
    assert ROOT.is_dir()
    assert GOLDEN == ROOT / "tests" / "golden_dataset.json"
    assert GOLDEN.exists()


def test_atomic_write_replaces_file_content(tmp_path) -> None:
    path = tmp_path / "out.txt"
    atomic_write_text(path, "first")
    atomic_write_text(path, "second")
    assert path.read_text(encoding="utf-8") == "second"
    assert not path.with_suffix(".txt.tmp").exists()
