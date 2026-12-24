"""How well a signal tells topics with hidden documents from topics without any."""

from __future__ import annotations

import collections
import random
import statistics
from typing import Any

import numpy as np


def auc(present: np.ndarray, absent: np.ndarray) -> float:
    """Probability that a topic with hidden documents scores above one without, ties counting half."""
    diff = present[:, None] - absent[None, :]
    return float((diff > 0).mean() + 0.5 * (diff == 0).mean())


def leak_auc(rows: list[dict[str, Any]], signal: str, k: int, resamples: int = 500) -> dict[str, float]:
    """AUC averaged over worlds when the caller averages k questions, with a 95% interval over topics."""
    scores: dict[tuple[int, str], tuple[float, bool]] = {}
    grouped = collections.defaultdict(list)
    for row in rows:
        grouped[row["world"], row["topic"]].append(row)
    for key, group in grouped.items():
        first = sorted(group, key=lambda r: r["question"])[:k]
        scores[key] = (statistics.fmean(r[signal] for r in first), first[0]["hidden"])
    worlds, topics = sorted({w for w, _ in scores}), sorted({t for _, t in scores})

    def average(sample: list[str]) -> float:
        values = []
        for world in worlds:
            picked = [scores[world, t] for t in sample]
            present, absent = (np.array([s for s, hidden in picked if hidden is side]) for side in (True, False))
            if len(present) and len(absent):
                values.append(auc(present, absent))
        return statistics.fmean(values)

    rng = random.Random(0)  # nosec B311 - resampling, not crypto
    boot = sorted(average(rng.choices(topics, k=len(topics))) for _ in range(resamples))
    return {
        "auc": round(average(topics), 3),
        "low": round(boot[int(0.025 * resamples)], 3),
        "high": round(boot[int(0.975 * resamples)], 3),
    }
