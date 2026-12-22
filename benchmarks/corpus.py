"""Text for the experiments in benchmarks/existence_leak.py: the Python standard library's docstrings,
one topic per module, and random filler. Nothing is downloaded except the embedding model."""

from __future__ import annotations

import ast
import collections
import random
import sysconfig
from pathlib import Path

import numpy as np

from app.core.config import get_settings
from app.ingestion.pipeline import embedding_text
from app.retrieval.embeddings import build_embedder
from benchmarks.probe import Chunk

QUESTIONS = 10  # held-out questions per topic
MIN_TOPIC = 40  # docstrings a module needs to be a candidate topic; smaller ones are public background
Question = tuple[str, int, str, list[float]]  # topic, number within it, text, embedding
SKIP = {"site-packages", "test", "tests", "idlelib", "lib2to3"}


def docstrings() -> dict[str, list[tuple[str, str]]]:
    """(qualified name, docstring) of the standard library, grouped by top-level module."""
    root = Path(sysconfig.get_paths()["stdlib"])
    topics: dict[str, list[tuple[str, str]]] = collections.defaultdict(list)
    for path in sorted(root.rglob("*.py")):
        parts = path.relative_to(root).parts
        if SKIP & set(parts):
            continue
        for node in ast.walk(ast.parse(path.read_bytes())):
            if isinstance(node, (ast.Module, ast.ClassDef, ast.FunctionDef, ast.AsyncFunctionDef)):
                doc = ast.get_docstring(node)
                if doc and len(doc) >= 60:
                    topics[parts[0].removesuffix(".py")].append((getattr(node, "name", path.stem), doc[:1500]))
    return dict(topics)


async def embedded_corpus(cache: Path) -> tuple[dict[str, list[tuple[str, list[float]]]], list[Question]]:
    """Chunks per topic, and for each candidate topic the held-out questions a caller would ask."""
    topics = docstrings()
    rng = random.Random(7)  # nosec B311 - fixed split, not crypto
    held: dict[str, list[tuple[str, str]]] = {}
    for name in sorted(topics):
        if len(topics[name]) >= MIN_TOPIC:
            rng.shuffle(topics[name])
            held[name], topics[name] = topics[name][:QUESTIONS], topics[name][QUESTIONS:]
    passages = [(t, doc) for t in sorted(topics) for _, doc in topics[t]]
    questions = [(t, f"{t}: {doc.split('. ')[0][:200]}") for t in held for _, doc in held[t]]
    if cache.exists():  # noqa: ASYNC240 - a benchmark, nothing else is on the loop
        saved = np.load(cache)
        vectors, qvectors = saved["passages"], saved["questions"]
    else:
        embedder = build_embedder(get_settings())
        inputs = [embedding_text(t, name, doc) for t in sorted(topics) for name, doc in topics[t]]
        vectors = np.array(await embedder.embed_documents(inputs), dtype=np.float32)
        qvectors = np.array(await embedder.embed_queries([q for _, q in questions]), dtype=np.float32)
        cache.parent.mkdir(parents=True, exist_ok=True)
        np.savez(cache, passages=vectors, questions=qvectors)
    if len(vectors) != len(passages):
        raise SystemExit(f"{cache} was built from another Python version; delete it")
    chunks = collections.defaultdict(list)
    for (topic, doc), vector in zip(passages, vectors, strict=True):
        chunks[topic].append((doc, vector.tolist()))
    asked = [
        (topic, i % QUESTIONS, question, vector.tolist())
        for i, ((topic, question), vector) in enumerate(zip(questions, qvectors, strict=True))
    ]
    return dict(chunks), asked


def synthetic(n: int, level: int, words: str = "") -> list[Chunk]:
    rng = np.random.default_rng(n + level)
    vectors = rng.normal(size=(n, get_settings().embedding_dim))
    vectors /= np.linalg.norm(vectors, axis=1, keepdims=True)
    vocabulary = [f"word{i}" for i in range(3000)]
    pick = random.Random(n)  # nosec B311 - filler text, not crypto
    return [(f"{words} {' '.join(pick.choices(vocabulary, k=150))}", v.tolist(), level) for v in vectors]
