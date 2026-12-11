"""Where the seconds go, per stage, on the golden set.

Two measurements, both of the real code path:

  retrieval  No model calls. Embedding, hybrid search, reranking and parent loading, timed per
             case, for each candidate count given. The reranker is the one configured in
             RERANKER_MODEL, so the numbers are for the model that is actually served.

  chat       The whole request through run_chat, with a model client that sleeps according to a
             documented latency model instead of calling a provider. Every local stage (database,
             embeddings, reranker, cache, persistence) is real; only the provider's time is
             modelled, because a benchmark cannot hold a free-tier API key.

    python -m benchmarks.latency retrieval --rerank-candidates 30,12
    python -m benchmarks.latency chat --cases 12 --profile groq

Both write reports/latency-<mode>.md and print it. Set CACHE_ENABLED=false to measure the model
path rather than cache hits.
"""

from __future__ import annotations

import argparse
import asyncio
import json
import os
import re
import statistics
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
GOLDEN = ROOT / "tests" / "golden_dataset.json"
REPORTS = ROOT / "reports"


def percentile(values: list[float], fraction: float) -> float:
    if not values:
        return 0.0
    ordered = sorted(values)
    index = min(len(ordered) - 1, round(fraction * (len(ordered) - 1)))
    return round(ordered[index], 1)


def summarize(rows: list[dict[str, float]]) -> dict[str, dict[str, float]]:
    """p50 and p95 of every stage across cases."""
    stages = sorted({stage for row in rows for stage in row})
    out = {}
    for stage in stages:
        values = [row[stage] for row in rows if stage in row]
        out[stage] = {"p50_ms": percentile(values, 0.5), "p95_ms": percentile(values, 0.95), "n": len(values)}
    return out


def markdown(title: str, table: dict[str, dict[str, float]], note: str = "") -> str:
    lines = [f"# {title}", "", note, "", "| Stage | p50 ms | p95 ms | n |", "|---|---|---|---|"]
    for stage, stats in table.items():
        lines.append(f"| {stage} | {stats['p50_ms']} | {stats['p95_ms']} | {stats['n']} |")
    return "\n".join(lines) + "\n"


# A provider latency model, so the chat measurement includes the model round trips. Prefill and
# decode rates are for a hosted 100B-class model on a fast accelerator; change them with --profile.
PROFILES = {
    "groq": {"ttft_s": 0.25, "prefill_tps": 2500.0, "decode_tps": 110.0, "grader_decode_tps": 190.0},
    "local": {"ttft_s": 0.08, "prefill_tps": 900.0, "decode_tps": 25.0, "grader_decode_tps": 25.0},
}


@dataclass
class ModelledLLM:
    """Deterministic replies, and a sleep that stands in for the provider's time."""

    profile: dict[str, float]
    model: str = "modelled-120b"
    grader_model: str = "modelled-20b"
    calls: list[dict[str, Any]] = field(default_factory=list)

    @staticmethod
    def _tokens(text: str) -> int:
        return max(1, len(text) // 4)

    async def _sleep(self, prompt_tokens: int, output_tokens: int, decode_tps: float) -> None:
        seconds = self.profile["ttft_s"] + prompt_tokens / self.profile["prefill_tps"] + output_tokens / decode_tps
        await asyncio.sleep(seconds)

    async def chat(
        self,
        messages: list[dict[str, str]],
        *,
        model: str | None = None,
        json_mode: bool = False,
        max_tokens: int | None = None,
        name: str = "llm",
    ) -> Any:
        from app.agents.llm import LLMResult

        prompt_tokens = sum(self._tokens(m["content"]) for m in messages)
        reply = self._reply(name, messages)
        output_tokens = self._tokens(reply)
        decode = self.profile["grader_decode_tps"] if name != "generate" else self.profile["decode_tps"]
        await self._sleep(prompt_tokens, output_tokens, decode)
        self.calls.append({"node": name, "prompt_tokens": prompt_tokens, "output_tokens": output_tokens})
        return LLMResult(reply, model or self.model, prompt_tokens, output_tokens)

    async def stream(self, messages: list[dict[str, str]], *, model: str | None = None, max_tokens: int | None = None):
        result = await self.chat(messages, model=model, name="generate")
        for word in re.findall(r"\S+\s*", result.text):
            yield word

    def _reply(self, name: str, messages: list[dict[str, str]]) -> str:
        user = messages[-1]["content"]
        lower = user.lower()
        if name == "rewrite_query":
            latest = user.split("Latest message:")[-1].strip()
            return json.dumps({"standalone_question": latest, "search_queries": [latest]})
        if name == "route_intent":
            if any(word in lower for word in ("weather", "poem", "football", "recipe")):
                return json.dumps({"intent": "out_of_scope", "reason": "unrelated"})
            if "how many" in lower and "refund window" in lower:
                return json.dumps(
                    {
                        "intent": "hybrid_both",
                        "reason": "data and policy",
                        "data_question": "How many refunded orders were there in Q1 2026?",
                        "document_question": "What is the refund window?",
                    }
                )
            if "how many" in lower or "revenue" in lower:
                return json.dumps({"intent": "structured_sql", "reason": "counting"})
            return json.dumps({"intent": "unstructured_rag", "reason": "policy"})
        if name == "grade_context":
            blocks = re.split(r"^\[\d+\] ", user, flags=re.M)[1:]
            question = user.split("\n", 1)[0].lower()
            words = [w for w in re.findall(r"[a-z0-9\-]{4,}", question) if w not in {"question", "what", "does"}]
            relevant = [i for i, block in enumerate(blocks, start=1) if any(w in block.lower() for w in words)]
            return json.dumps(
                {"relevant": relevant, "sufficient": bool(relevant), "missing": "" if relevant else "nothing relevant"}
            )
        if name == "verify_hallucination":
            return json.dumps({"unsupported": [], "grounded": True})
        if name == "sql.generate":
            if "refunded" in lower:
                return json.dumps(
                    {
                        "sql": "select count(*) as refunded_orders from sales.orders where status = 'refunded'",
                        "explanation": "count",
                    }
                )
            return json.dumps({"sql": None, "explanation": "not covered"})
        if name == "generate":
            sources = messages[0]["content"].split("Sources:\n", 1)[-1]
            first = re.search(r"^\[1\] (\[[^\]]+\])[^\n]*\n(.+?)(?:\n\n\[\d+\] |\Z)", sources, flags=re.S | re.M)
            if not first:
                return "The sources do not cover this. [1]"
            sentence = re.split(r"(?<=[.!?])\s", first.group(2).replace("\n", " ").strip())[0]
            return f"{sentence} {first.group(1)}"
        return "{}"


async def measure_retrieval(candidate_counts: list[int], limit: int | None) -> dict[str, Any]:
    from app.core.config import AccessLevel, Principal, get_settings
    from app.db.session import get_sessionmaker
    from app.retrieval.embeddings import build_embedder
    from app.retrieval.hybrid_search import HybridSearcher
    from app.retrieval.reranker import build_reranker, rerank

    settings = get_settings()
    embedder = build_embedder(settings)
    reranker = build_reranker(settings.rerank_enabled, settings.reranker_model)
    searcher = HybridSearcher(embedder, settings)
    data = json.loads(GOLDEN.read_text(encoding="utf-8"))
    principals = {
        name: Principal(
            name=f"eval:{name}",
            departments=frozenset(spec.get("departments", [])),
            clearance=AccessLevel[spec.get("clearance", "public").upper()],
        )
        for name, spec in data["principals"].items()
    }
    cases = [
        case
        for case in data["cases"]
        if case["expect"] == "answer" and case.get("reference_contexts") and not case.get("history")
    ]
    if limit:
        cases = cases[:limit]

    rows: list[dict[str, float]] = []
    for case in cases:
        who = principals[case["principal"]]
        row: dict[str, float] = {}
        started = time.perf_counter()
        await embedder.embed_query(case["question"])
        row["embed"] = round((time.perf_counter() - started) * 1000, 1)
        async with get_sessionmaker()() as session:
            started = time.perf_counter()
            hits = await searcher.search_children(session, case["question"], who, limit=20)
            row["search"] = round((time.perf_counter() - started) * 1000, 1)
            for count in candidate_counts:
                candidates = hits[:count]
                started = time.perf_counter()
                top = await rerank(reranker, case["question"], candidates, settings.reranker_top_n)
                row[f"rerank@{count}"] = round((time.perf_counter() - started) * 1000, 1)
                started = time.perf_counter()
                await searcher.parents_for(session, top, who, settings.context_parents)
                row[f"parents@{count}"] = round((time.perf_counter() - started) * 1000, 1)
                row[f"total@{count}"] = round(
                    row["embed"] + row["search"] + row[f"rerank@{count}"] + row[f"parents@{count}"], 1
                )
        rows.append(row)
    return {"cases": len(cases), "reranker": reranker.name, "table": summarize(rows)}


async def measure_chat(cases_limit: int | None, profile: str) -> dict[str, Any]:
    from redis.asyncio import Redis

    from app.api.v1.deps import build_services
    from app.api.v1.endpoints.chat import ChatRequest, run_chat
    from app.core.config import AccessLevel, Principal, get_settings

    settings = get_settings()
    llm = ModelledLLM(PROFILES[profile])
    redis = Redis.from_url(settings.redis_url)
    services = await build_services(settings, redis, llm=llm)  # type: ignore[arg-type]
    data = json.loads(GOLDEN.read_text(encoding="utf-8"))
    principals = {
        name: Principal(
            name=f"eval:{name}",
            departments=frozenset(spec.get("departments", [])),
            clearance=AccessLevel[spec.get("clearance", "public").upper()],
        )
        for name, spec in data["principals"].items()
    }
    cases = data["cases"]
    if cases_limit:
        cases = cases[:cases_limit]

    rows: list[dict[str, float]] = []
    llm_calls: list[int] = []
    for case in cases:
        before = len(llm.calls)
        final: dict[str, Any] = {}
        async for event, payload in run_chat(
            services, principals[case["principal"]], ChatRequest(question=case["question"], stream=False)
        ):
            if event == "final":
                final = payload
        timings = {f"stage.{k}": v for k, v in final.get("timings", {}).items()}
        timings["total"] = final.get("latency_ms", 0.0)
        rows.append(timings)
        llm_calls.append(len(llm.calls) - before)
        print(f"{case['id']:>5} {timings['total']:>8.0f} ms  llm_calls={llm_calls[-1]}", flush=True)
    await services.sql_tool.close()
    await redis.aclose()
    table = summarize(rows)
    table["llm_calls"] = {
        "p50_ms": float(statistics.median(llm_calls)) if llm_calls else 0.0,
        "p95_ms": float(max(llm_calls)) if llm_calls else 0.0,
        "n": len(llm_calls),
    }
    return {"cases": len(cases), "profile": profile, "table": table, "calls": llm.calls}


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("mode", choices=["retrieval", "chat"])
    parser.add_argument("--cases", type=int, help="first N answerable cases (default: all)")
    parser.add_argument("--rerank-candidates", default="30,12")
    parser.add_argument("--profile", default="groq", choices=sorted(PROFILES))
    parser.add_argument("--out", default=None)
    args = parser.parse_args()

    REPORTS.mkdir(exist_ok=True)
    os.environ.setdefault("CACHE_ENABLED", "false")
    if args.mode == "retrieval":
        counts = [int(n) for n in args.rerank_candidates.split(",") if n.strip()]
        payload = asyncio.run(measure_retrieval(counts, args.cases))
        title = f"Retrieval latency, {payload['reranker']}"
        note = f"{payload['cases']} answerable cases, no model calls, cache disabled."
    else:
        payload = asyncio.run(measure_chat(args.cases, args.profile))
        title = f"Chat latency, provider profile {payload['profile']}"
        note = (
            f"{payload['cases']} golden cases through run_chat. Database, embeddings, reranker and "
            "persistence are real; the provider's time comes from the latency model in this file."
        )
    text = markdown(title, payload["table"], note)
    out = Path(args.out) if args.out else REPORTS / f"latency-{args.mode}.md"
    out.write_text(text, encoding="utf-8")
    (out.with_suffix(".json")).write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(text)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
