"""The MCP tool returns cited passages and never one the caller's key may not read."""

from __future__ import annotations

from typing import Any

from mcp.client import Client

from app.api.v1.deps import build_services
from app.core.config import get_settings
from app.mcp_server import build_server
from tests.conftest import ScriptedLLM, principal

QUESTION = "onboarding laptop setup for new engineers"


async def sources(redis: Any, **who: Any) -> set[str]:
    services = await build_services(get_settings(), redis, llm=ScriptedLLM())
    async with Client(build_server(services, principal(**who))) as client:
        result = await client.call_tool("search_documents", {"query": QUESTION, "limit": 10})
    assert not result.is_error, result.content
    return {block["source"] for block in result.structured_content["result"]}


async def test_search_respects_the_callers_access(corpus: dict[str, str], redis: Any) -> None:
    public = await sources(redis)
    engineer = await sources(redis, departments=("engineering",), clearance="internal")

    assert public and all("product-faq" in s for s in public)
    assert any("onboarding-guide" in s for s in engineer)
