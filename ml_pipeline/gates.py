"""Pass or fail, for both evaluation stages."""

from __future__ import annotations

import math
import os
from typing import Any

THRESHOLDS = {
    "faithfulness": float(os.environ.get("GATE_FAITHFULNESS", "0.85")),
    "context_recall": float(os.environ.get("GATE_CONTEXT_RECALL", "0.80")),
    "refusal_accuracy": float(os.environ.get("GATE_REFUSAL_ACCURACY", "0.85")),
    # A run where the model provider failed (rate limits, outages) refuses nearly everything;
    # that must not pass as a careful agent.
    "answer_rate": float(os.environ.get("GATE_ANSWER_RATE", "0.60")),
    "rbac_leaks": 0,
    # retrieval stage, no model calls: the reranked search must keep the answering passage in the top five
    "hit@5": float(os.environ.get("GATE_HIT5", "0.95")),
}


def check_gate(scores: dict[str, Any]) -> list[str]:
    failures = []
    for metric in ("faithfulness", "context_recall", "refusal_accuracy", "answer_rate"):
        value = scores.get(metric)
        # NaN compares false with everything, so an unscored metric would slip through a plain `<`.
        if not isinstance(value, (int, float)) or not math.isfinite(value):
            failures.append(f"{metric} could not be scored ({value})")
        elif value < THRESHOLDS[metric]:
            failures.append(f"{metric} {value:.3f} < {THRESHOLDS[metric]:.2f}")
    if scores["rbac_leaks"]:
        failures.append(f"{len(scores['rbac_leaks'])} access-control leak(s)")
    return failures


def check_retrieval_gate(payload: dict[str, Any]) -> list[str]:
    failures = []
    # the last mode is the one served: hybrid, then the reranker when it is on
    hit5 = list(payload["modes"].values())[-1]["hit@5"]
    if hit5 < THRESHOLDS["hit@5"]:
        failures.append(f"hit@5 {hit5:.3f} < {THRESHOLDS['hit@5']:.2f}")
    if payload["rbac_leaks"]:
        failures.append(f"{len(payload['rbac_leaks'])} access-control leak(s)")
    return failures
