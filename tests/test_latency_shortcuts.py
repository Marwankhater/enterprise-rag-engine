"""The two places a model round trip is skipped, and what guards each of them."""

from __future__ import annotations

import json
from typing import Any

from app.agents.graph import build_graph
from app.agents.nodes import AgentNodes, cited_sources
from app.core.config import get_settings
from app.db.session import get_sessionmaker
from app.retrieval.embeddings import build_embedder
from app.retrieval.hybrid_search import ContextBlock, HybridSearcher
from app.retrieval.reranker import PassthroughReranker
from app.retrieval.sql_tool import SQLTool
from tests.conftest import ScriptedLLM, principal

ENGINEER = principal("engineer", ("engineering",), "internal")


class ConfidentReranker:
    """A cross-encoder stand-in that scores the first passage high and the rest low."""

    name = "confident"

    def __init__(self, top: float) -> None:
        self.top = top

    async def score(self, query: str, passages: list[str]) -> list[float]:
        return [self.top] + [0.01] * (len(passages) - 1)


async def run(question: str, reranker: Any, llm: ScriptedLLM) -> dict[str, Any]:
    settings = get_settings()
    embedder = build_embedder(settings)
    sql_tool = SQLTool(llm, settings)
    nodes = AgentNodes(llm, HybridSearcher(embedder, settings), reranker, sql_tool, get_sessionmaker(), settings)
    try:
        return await build_graph(nodes, settings).ainvoke(
            {"question": question, "history": [], "principal": ENGINEER, "steps": [], "usage": [], "timings": {}}
        )
    finally:
        await sql_tool.close()


async def test_a_confident_top_passage_skips_the_grader(corpus: dict[str, str]) -> None:
    llm = ScriptedLLM()
    state = await run("How fast must an on-call engineer acknowledge a page?", ConfidentReranker(0.97), llm)
    assert state.get("refusal") is None
    assert [name for name, _ in llm.calls if name == "grade_context"] == []
    assert "grade.skipped" in state["timings"]


async def test_a_weak_top_passage_is_still_graded(corpus: dict[str, str]) -> None:
    llm = ScriptedLLM()
    await run("How fast must an on-call engineer acknowledge a page?", ConfidentReranker(0.3), llm)
    assert [name for name, _ in llm.calls].count("grade_context") == 1


async def test_the_passthrough_reranker_never_skips_grading(corpus: dict[str, str]) -> None:
    """Its scores are positions, not relevance, so the shortcut would fire on every request."""
    llm = ScriptedLLM()
    await run("How fast must an on-call engineer acknowledge a page?", PassthroughReranker(), llm)
    assert [name for name, _ in llm.calls].count("grade_context") == 1


async def test_verification_reads_only_the_cited_passages(corpus: dict[str, str]) -> None:
    llm = ScriptedLLM()
    await run("How fast must an on-call engineer acknowledge a page?", PassthroughReranker(), llm)
    verify_prompt = next(m for name, m in llm.calls if name == "verify_hallucination")[-1]["content"]
    generate_prompt = next(m for name, m in llm.calls if name == "generate")[0]["content"]
    assert "Sources:\n" in verify_prompt
    # The verifier sees fewer sources than the answer prompt, but never none.
    assert verify_prompt.count("\n[") <= generate_prompt.split("Sources:\n", 1)[1].count("\n[")


def test_cited_sources_keeps_the_numbering_the_answer_uses() -> None:
    blocks = [
        ContextBlock("p1", "d1", "Handbook", "handbook.md", "Leave", 3, 3, "Twenty five days.", 1.0),
        ContextBlock("p2", "d2", "FAQ", "faq.txt", "Plans", 1, 1, "Pro is 29 dollars.", 0.5),
    ]
    answer = f"Twenty five days {blocks[0].citation}."
    rendered = cited_sources(blocks, None, answer)
    assert rendered.startswith(f"[1] {blocks[0].citation}")
    assert blocks[1].citation not in rendered
    assert cited_sources(blocks, None, "Nothing cited.") == ""


async def test_a_refusal_keeps_the_retry_when_grading_is_skipped(corpus: dict[str, str]) -> None:
    """Skipping the grader must not turn an unanswerable question into an answer."""
    llm = ScriptedLLM({"verify_hallucination": [json.dumps({"unsupported": ["a claim"], "grounded": False})] * 2})
    state = await run("How fast must an on-call engineer acknowledge a page?", ConfidentReranker(0.97), llm)
    assert state["refusal"] == "unverified"
