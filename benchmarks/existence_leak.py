"""Can a caller learn that documents they may not read exist, without seeing any of them?

The read filter keeps restricted text out of every result. An HNSW index is walked first and
filtered afterwards, so restricted chunks near the question can still leave a list short or change
how much work the search does. This measures both. Method and findings: docs/existence-leak.md.

  leak     Distinguishing game on real text (docstrings of the Python standard library, one topic
           per module). In every world a random half of the topics is ingested as restricted and
           the other half is not ingested at all. The caller has public clearance, asks about each
           topic, and guesses which half it is in. AUC 0.5 is a coin toss, 1.0 is certainty.
  canary   The keyword side alone: a code word that occurs only in n restricted chunks.
  scale    Latency of both scan modes as the number of readable chunks grows.

    python -m benchmarks.existence_leak leak
    python -m benchmarks.existence_leak canary
    python -m benchmarks.existence_leak scale

It empties the documents of the database in DATABASE_URL, so it only runs with --wipe-database.
"""

from __future__ import annotations

import argparse
import asyncio
import collections
import itertools
import json
import random
import statistics
from pathlib import Path
from typing import Any

import numpy as np

from app.core.config import AccessLevel
from app.db.session import dispose, get_sessionmaker
from benchmarks.corpus import QUESTIONS, Question, embedded_corpus, synthetic
from benchmarks.probe import ARMS, CANDIDATES, EF_SEARCH, Chunk, Probe, load
from benchmarks.scoring import leak_auc
from ml_pipeline._paths import ROOT, atomic_write_text

RESTRICTED = int(AccessLevel.CONFIDENTIAL)
SIGNALS = ("missing", "latency_ms", "pages", "discarded")  # the caller can see the first two

Key = tuple[str, str, int]  # arm, topic, question


# Leak ----------------------------------------------------------------------------------------


async def work_of(probe: Probe, asked: list[Question]) -> dict[Key, dict[str, Any]]:
    """What each arm did and returned for each question. The exact arm's dense list is the ground truth."""
    rows: dict[Key, dict[str, Any]] = {}
    truth: dict[tuple[str, int], set[str]] = {}
    for arm in reversed(ARMS):
        await probe.configure(arm)
        for topic, i, question, vector in asked:
            hits, work = await probe.explained(arm, question, vector)
            dense = {h.child_id for h in hits if h.dense_rank}
            best = truth.setdefault((topic, i), dense)
            found = {"missing": CANDIDATES - len(dense), "recall": len(dense & best) / max(len(best), 1)}
            rows[arm, topic, i] = {"arm": arm, "topic": topic, "question": i, **found, **work}
    return rows


async def latency_of(probe: Probe, asked: list[Question], repeats: int, seed: int) -> dict[Key, float]:
    """Fastest of a few runs, in one shuffled order, so machine load falls on every arm alike."""
    jobs = [(arm, question) for arm in ARMS for question in asked]
    order = random.Random(seed)  # nosec B311 - measurement order, not crypto
    fastest: dict[Key, float] = {}
    for _ in range(repeats):
        order.shuffle(jobs)
        for arm, (topic, i, question, vector) in jobs:
            await probe.configure(arm)
            took = await probe.timed(arm, question, vector)
            fastest[arm, topic, i] = min(took, fastest.get((arm, topic, i), took))
    return fastest


async def measure_world(world: int, hidden: set[str], asked: list[Question], repeats: int) -> list[dict[str, Any]]:
    async with get_sessionmaker()() as session:
        probe = Probe(session)
        rows = await work_of(probe, asked)
        latency = await latency_of(probe, asked, repeats, world)
    return [
        {**row, "world": world, "hidden": row["topic"] in hidden, "latency_ms": latency[key]}
        for key, row in rows.items()
    ]


def crowded(row: dict[str, Any]) -> bool:
    """The rule: too few of the nearest chunks are left for the caller to fill the list."""
    return row["restricted_nearby"] > EF_SEARCH - CANDIDATES


def restricted_nearby(chunks: list[Chunk], asked: list[Question]) -> dict[tuple[str, int], int]:
    """How many of the EF_SEARCH nearest chunks are restricted, from the embeddings alone."""
    vectors = np.array([vector for _, vector, _ in chunks], dtype=np.float32)
    vectors /= np.linalg.norm(vectors, axis=1, keepdims=True)
    restricted = np.array([level == RESTRICTED for *_, level in chunks])
    return {
        (topic, i): int(restricted[np.argsort(-(vectors @ np.array(vector, dtype=np.float32)))[:EF_SEARCH]].sum())
        for topic, i, _, vector in asked
    }


def summarize(rows: list[dict[str, Any]]) -> dict[str, Any]:
    """Per arm: how well each signal gives the hidden topics away, and what the arm costs."""
    summary: dict[str, Any] = {}
    for arm in ARMS:
        mine = [r for r in rows if r["arm"] == arm]
        scores: dict[str, dict[str, Any]] = collections.defaultdict(dict)
        for signal, k in itertools.product(SIGNALS, (1, 3, QUESTIONS)):
            scores[signal][str(k)] = leak_auc(mine, signal, k)
        summary[arm] = {
            "auc": dict(scores),
            "recall@30": round(statistics.fmean(r["recall"] for r in mine), 3),
            "short_lists": {
                side: sum(r["missing"] > 0 for r in mine if r["hidden"] is hidden)
                for side, hidden in (("restricted", True), ("absent", False))
            },
            "predicted_short": sum(crowded(r) for r in mine),
            "predicted_and_short": sum(crowded(r) and r["missing"] > 0 for r in mine),
            "questions": len(mine),
            "latency_p50_ms": round(statistics.median(r["latency_ms"] for r in mine), 1),
            "used_hnsw": round(statistics.fmean(r["used_hnsw"] for r in mine), 3),
        }
    return summary


async def leak(splits: int, repeats: int, filler: int, cache: Path) -> dict[str, Any]:
    chunks, asked = await embedded_corpus(cache)
    candidates = sorted({topic for topic, *_ in asked})
    flat = [(topic, doc, vector) for topic in chunks for doc, vector in chunks[topic]]
    background = [(doc, vector, 0) for topic, doc, vector in flat if topic not in candidates]
    # Readable rows far from every question. On a small table PostgreSQL reads all of it instead of
    # walking the HNSW index, and there is nothing to measure.
    background += synthetic(filler, 0)
    rows: list[dict[str, Any]] = []
    for split in range(splits):
        order = random.Random(split).sample(candidates, len(candidates))  # nosec B311
        half = len(order) // 2
        for side, hidden in enumerate((set(order[:half]), set(order[half:]))):
            world = 2 * split + side
            corpus = background + [(doc, vector, RESTRICTED) for topic, doc, vector in flat if topic in hidden]
            nearby = restricted_nearby(corpus, asked)
            await load(corpus)
            for row in await measure_world(world, hidden, asked, repeats):
                rows.append({**row, "restricted_nearby": nearby[row["topic"], row["question"]]})
            if not all(row["used_hnsw"] for row in rows if row["arm"] != "exact"):
                raise SystemExit("PostgreSQL did not use the HNSW index; raise --filler")
            print(f"world {world + 1}/{2 * splits} done", flush=True)
    return {
        "topics": len(candidates),
        "readable_chunks": len(background),
        "of_which_filler": filler,
        "hidden_chunks_per_topic": {t: len(chunks[t]) for t in candidates},
        "worlds": 2 * splits,
        "arms": summarize(rows),
        "rows": rows,
    }


# Canary and scale ----------------------------------------------------------------------------


async def extra_pages(probe: Probe, arm: str, vector: list[float]) -> dict[str, Any]:
    """Pages read for the code word beyond those for a word that is nowhere in the corpus."""
    await probe.configure(arm)
    samples = []
    for _ in range(7):  # alternating, so catalog reads that come and go cancel out
        _, unknown = await probe.explained(arm, "zzzunknown", vector, "sparse")
        hits, work = await probe.explained(arm, "nightingale", vector, "sparse")
        samples.append(work["pages"] - unknown["pages"])
    return {"returned": len(hits), "extra_pages": statistics.median(samples), "samples": samples}


async def canary(counts: list[int]) -> list[dict[str, Any]]:
    out = []
    base = synthetic(4000, 0)
    for n in counts:
        await load(base + (synthetic(n, RESTRICTED, "nightingale") if n else []))
        async with get_sessionmaker()() as session:
            probe = Probe(session)
            row = {arm: await extra_pages(probe, arm, base[0][1]) for arm in ("index", "exact")}
        out.append({"hidden_chunks": n, **row})
        print(out[-1], flush=True)
    return out


async def scale(sizes: list[int]) -> list[dict[str, Any]]:
    out = []
    for n in sizes:
        chunks = synthetic(n, 0)
        await load(chunks)
        async with get_sessionmaker()() as session:
            probe = Probe(session)
            row: dict[str, Any] = {"readable_chunks": n}
            for arm in ("index", "exact"):
                await probe.configure(arm)
                times = [await probe.timed(arm, "word1 word2 word3", chunks[i][1]) for i in range(25)][5:]
                row[arm] = {"p50_ms": round(statistics.median(times), 1), "min_ms": round(min(times), 1)}
            out.append(row)
            print(row, flush=True)
    return out


async def run(args: argparse.Namespace) -> None:
    try:
        if args.mode == "leak":
            result: Any = await leak(args.splits, args.repeats, args.filler, args.cache)
        elif args.mode == "canary":
            result = await canary([0, 1, 2, 5, 20, 100])
        else:
            result = await scale([int(n) for n in args.sizes.split(",")])
    finally:
        await dispose()
    rows = result.pop("rows", None) if isinstance(result, dict) else None
    atomic_write_text(ROOT / "reports" / f"existence-{args.mode}.json", json.dumps(result, indent=1) + "\n")
    if rows is not None:
        atomic_write_text(args.cache.with_suffix(".rows.json"), json.dumps(rows))
    print(json.dumps(result, indent=1))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("mode", choices=("leak", "canary", "scale"))
    parser.add_argument("--splits", type=int, default=2, help="random halvings of the topics; two worlds each")
    parser.add_argument("--repeats", type=int, default=1, help="timed runs per question; the fastest is kept")
    parser.add_argument("--filler", type=int, default=5000, help="random readable chunks added to the corpus")
    parser.add_argument("--sizes", default="1000,5000,20000")
    parser.add_argument("--cache", type=Path, default=ROOT / ".bench" / "stdlib-embeddings.npz")
    parser.add_argument("--wipe-database", action="store_true", help="required: the documents table is emptied")
    args = parser.parse_args()
    if not args.wipe_database:
        parser.error("this empties the documents in DATABASE_URL; pass --wipe-database to confirm")
    asyncio.run(run(args))


if __name__ == "__main__":
    main()
