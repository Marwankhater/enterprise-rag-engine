"""The scoring behind docs/existence-leak.md, on inputs whose answer is known."""

from __future__ import annotations

import numpy as np

from benchmarks.corpus import docstrings
from benchmarks.existence_leak import RESTRICTED, restricted_nearby, summarize
from benchmarks.probe import ARMS, HNSW, plan_work
from benchmarks.scoring import auc, leak_auc


def test_auc_is_the_chance_of_ranking_a_hidden_topic_first() -> None:
    assert auc(np.array([3.0, 4.0]), np.array([1.0, 2.0])) == 1.0
    assert auc(np.array([1.0, 2.0]), np.array([3.0, 4.0])) == 0.0
    assert auc(np.array([1.0, 1.0]), np.array([1.0, 1.0])) == 0.5


def test_leak_auc_separates_a_leaking_signal_from_a_flat_one() -> None:
    rows = [
        {"world": w, "topic": t, "question": q, "hidden": t % 2 == w, "leaking": t % 2 == w, "flat": 7}
        for w in range(2)
        for t in range(10)
        for q in range(3)
    ]
    assert leak_auc(rows, "leaking", 3)["auc"] == 1.0
    assert leak_auc(rows, "flat", 3) == {"auc": 0.5, "low": 0.5, "high": 0.5}


def test_plan_work_adds_up_the_index_branch_only() -> None:
    scan = {"Node Type": "Index Scan", "Index Name": HNSW, "Rows Removed by Filter": 70}
    pages = {"Shared Hit Blocks": 100, "Shared Read Blocks": 5}
    plan = {"Node Type": "Limit", **pages, "Plans": [{**scan, **pages}]}
    work = plan_work(plan, {"dense_pages": 0, "keyword_pages": 0, "discarded": 0, "used_hnsw": 0})
    assert work == {"dense_pages": 105, "keyword_pages": 0, "discarded": 70, "used_hnsw": 1}


def test_restricted_nearby_counts_only_the_nearest() -> None:
    near, far = [1.0, 0.0], [0.0, 1.0]
    chunks = [("a", near, RESTRICTED)] * 80 + [("b", near, 0)] * 20 + [("c", far, RESTRICTED)] * 50
    assert restricted_nearby(chunks, [("a", 0, "?", near)]) == {("a", 0): 80}


def test_corpus_has_enough_topics_to_play_the_game() -> None:
    topics = docstrings()
    assert sum(len(docs) >= 40 for docs in topics.values()) >= 20


def test_summary_reports_every_arm_separately() -> None:
    fixed = {
        "question": 0,
        "missing": 0,
        "restricted_nearby": 0,
        "discarded": 0,
        "latency_ms": 1.0,
        "recall": 1.0,
        "used_hnsw": 1,
    }
    rows = [
        {**fixed, "arm": arm, "world": w, "topic": t, "hidden": t % 2 == w, "pages": t % 2 == w and arm != "exact"}
        for arm in ARMS
        for w in range(2)
        for t in range(10)
    ]
    summary = summarize(rows)
    assert {arm: summary[arm]["auc"]["pages"]["1"]["auc"] for arm in ARMS} == {
        "index": 1.0,
        "index, one pass": 1.0,
        "exact": 0.5,
    }
