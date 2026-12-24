"""Loads a corpus and reports how hard PostgreSQL worked on each search the engine runs.

Shared by the experiments in benchmarks/existence_leak.py. The work is read from auto_explain on the
engine's own statements, so no query is re-implemented here. Loading auto_explain needs a superuser,
which the pgvector container's default role is.
"""

from __future__ import annotations

import asyncio
import io
import json
import time
import uuid
from typing import Any

from sqlalchemy import text
from sqlalchemy.ext.asyncio import AsyncSession

from app.core.config import AccessLevel, Principal, get_settings
from app.core.observability import MS_PER_SECOND
from app.db.session import get_engine
from app.retrieval.hybrid_search import ChildHit, HybridSearcher, vector_literal

VISITOR = Principal(name="visitor", departments=frozenset(), clearance=AccessLevel.PUBLIC)
CANDIDATES = 30
EF_SEARCH = 100  # hnsw.ef_search in app/db/session.py
# (scan mode, hnsw.iterative_scan)
ARMS = {"index": ("index", "relaxed_order"), "index, one pass": ("index", "off"), "exact": ("exact", "off")}
HNSW = "ix_child_chunks_embedding_hnsw"
EXPLAIN_ON = """
select set_config('auto_explain.log_analyze', 'on', false), set_config('auto_explain.log_buffers', 'on', false),
       set_config('auto_explain.log_timing', 'off', false), set_config('auto_explain.log_format', 'json', false),
       set_config('client_min_messages', 'log', false), set_config('auto_explain.log_min_duration', '0', false)
"""
EXPLAIN_OFF = """
select set_config('auto_explain.log_min_duration', '-1', false), set_config('client_min_messages', 'notice', false)
"""

Chunk = tuple[str, list[float], int]  # content, embedding, access level


async def load(chunks: list[Chunk]) -> None:
    """Replace the corpus in one COPY, then build the HNSW index, so no dead rows are left in it."""
    document, parent = uuid.uuid4(), uuid.uuid4()
    async with get_engine().begin() as conn:
        await conn.execute(text("truncate documents cascade"))
        await conn.execute(text(f"drop index if exists {HNSW}"))
        raw: Any = (await conn.get_raw_connection()).driver_connection
        await raw.execute(
            "insert into documents(id, title, source, mime_type, content_hash, access_level, embedding_model)"
            " values ($1, 'bench', 'bench', 'text/plain', $2, 0, 'bench')",
            document,
            document.hex,
        )
        await raw.execute(
            "insert into parent_chunks(id, document_id, position, heading_path, token_count, content)"
            " values ($1, $2, 0, '', 1, 'bench')",
            parent,
            document,
        )
        rows = []
        for i, (content, vector, level) in enumerate(chunks):
            body = content.replace("\\", "\\\\").replace("\t", " ").replace("\n", "\\n").replace("\r", "")
            rows.append(f"{uuid.uuid4()}\t{parent}\t{document}\t{i}\t{body}\t{vector_literal(vector)}\t{level}\n")
        await raw.copy_to_table(
            "child_chunks",
            source=io.BytesIO("".join(rows).encode()),
            columns=["id", "parent_id", "document_id", "position", "content", "embedding", "access_level"],
        )
        await conn.execute(
            text(
                f"create index {HNSW} on child_chunks using hnsw (embedding vector_cosine_ops)"
                " with (m = 16, ef_construction = 64)"
            )
        )
    async with get_engine().connect() as conn:
        auto = await conn.execution_options(isolation_level="AUTOCOMMIT")
        await auto.execute(text("vacuum analyze child_chunks"))


def plan_work(node: dict[str, Any], out: dict[str, float]) -> dict[str, float]:
    """Pages and discarded rows of the two index branches, from one auto_explain plan."""
    index = node.get("Index Name", "")
    if index == HNSW:
        out["dense_pages"] += node["Shared Hit Blocks"] + node["Shared Read Blocks"]
        out["discarded"] += node.get("Rows Removed by Filter", 0)
        out["used_hnsw"] = 1
    elif node["Node Type"] == "Bitmap Heap Scan" and node.get("Alias") == "c":
        out["keyword_pages"] += node["Shared Hit Blocks"] + node["Shared Read Blocks"]
    for child in node.get("Plans", []):
        plan_work(child, out)
    return out


class Probe:
    """Runs the engine's own search and reports what it did and how long it took."""

    def __init__(self, session: AsyncSession) -> None:
        self.session = session
        settings = get_settings()
        self.searchers = {
            scan: HybridSearcher(None, settings.model_copy(update={"retrieval_scan": scan}))  # type: ignore[arg-type]
            for scan in ("index", "exact")
        }

    async def search(self, arm: str, question: str, vector: list[float], mode: str = "hybrid") -> list[ChildHit]:
        return await self.searchers[ARMS[arm][0]].search_children(
            self.session, question, VISITOR, limit=2 * CANDIDATES, mode=mode, query_vector=vector
        )

    async def configure(self, arm: str) -> None:
        await self.session.execute(text(f"set hnsw.iterative_scan = {ARMS[arm][1]}"))

    async def timed(self, arm: str, question: str, vector: list[float], mode: str = "hybrid") -> float:
        started = time.perf_counter()
        await self.search(arm, question, vector, mode)
        return (time.perf_counter() - started) * MS_PER_SECOND

    async def explained(
        self, arm: str, question: str, vector: list[float], mode: str = "hybrid"
    ) -> tuple[list[ChildHit], dict[str, float]]:
        raw: Any = (await (await self.session.connection()).get_raw_connection()).driver_connection
        messages: list[str] = []

        def listen(_: Any, message: Any) -> None:
            messages.append(message.message)

        await self.session.execute(text("load 'auto_explain'"))
        await self.session.execute(text(EXPLAIN_ON))
        raw.add_log_listener(listen)
        try:
            hits = await self.search(arm, question, vector, mode)
            # The plan is logged when the statement's portal closes, which is when the next one starts.
            await self.session.execute(text("select 1"))
            await asyncio.sleep(0)
        finally:
            raw.remove_log_listener(listen)
            await self.session.execute(text(EXPLAIN_OFF))
        plan = next(json.loads(m[m.index("{") :])["Plan"] for m in messages if "from fused f" in m)
        work = {"pages": plan["Shared Hit Blocks"] + plan["Shared Read Blocks"]}
        return hits, plan_work(plan, {**work, "dense_pages": 0, "keyword_pages": 0, "discarded": 0, "used_hnsw": 0})
