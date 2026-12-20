"""MCP server: document search for MCP clients, under the same read rules as the chat API.

`python -m app.mcp_server` speaks MCP over stdio. The caller is the API key in MCP_API_KEY, resolved
by the configured AccessPolicy, so a client sees exactly what that key may read and nothing else.
"""

from __future__ import annotations

import asyncio
import os
from typing import Annotated, Any

from mcp.server import MCPServer
from pydantic import Field
from redis.asyncio import Redis

from app.api.v1.deps import Services, build_services
from app.core.config import Principal, get_settings
from app.core.security import authenticate
from app.db.models import AuditLog
from app.db.session import dispose
from app.retrieval.reranker import rerank


def build_server(services: Services, principal: Principal) -> MCPServer:
    server = MCPServer("enterprise-rag")
    settings = services.settings

    @server.tool()
    async def search_documents(
        query: Annotated[str, Field(min_length=1, max_length=2000)],
        limit: Annotated[int, Field(ge=1, le=10)] = 5,
    ) -> list[dict[str, Any]]:
        """Search the indexed documents (Arabic or English). Returns passages with their citation."""
        async with services.sessions() as session:
            hits = await services.searcher.search_children(session, query, principal)
            hits = await rerank(services.reranker, query, hits, settings.reranker_top_n)
            if services.reranker.name != "passthrough":
                hits = [h for h in hits if (h.rerank_score or 0.0) >= settings.min_rerank_score]
            blocks = await services.searcher.parents_for(session, hits, principal, limit)
            session.add(
                AuditLog(
                    principal=principal.name,
                    action="mcp_search",
                    detail={"query": query, "sources": [b.source for b in blocks]},
                )
            )
            await session.commit()
        return [{"citation": b.citation, "source": b.source, "text": b.content} for b in blocks]

    return server


async def main() -> None:
    settings = get_settings()
    redis = Redis.from_url(settings.redis_url)
    try:
        services = await build_services(settings, redis)
        principal = authenticate(os.environ.get("MCP_API_KEY"), settings, services.access_policy)
        await build_server(services, principal).run_stdio_async()
    finally:
        await redis.aclose()
        await dispose()


if __name__ == "__main__":
    asyncio.run(main())
