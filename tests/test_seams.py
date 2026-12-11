"""The three seams: loading them from configuration, and the engine asking them instead of itself."""

from __future__ import annotations

import json

import httpx
import pytest
from redis.asyncio import Redis

from app.api.v1.deps import build_services
from app.cache.semantic_cache import SemanticCache
from app.core.config import Principal, Settings, get_settings
from app.core.plugins import ComponentError, load_component
from app.core.security import RateLimiter
from app.main import create_app
from app.retrieval.hybrid_search import HybridSearcher
from app.retrieval.reranker import PassthroughReranker
from app.retrieval.sql_tool import SQLTool
from app.seams.base import AccessPolicy, DocumentSource, StructuredDataSource
from app.seams.defaults import ApiKeyAccessPolicy, PostgresSalesSource, UploadOnlySource
from tests.conftest import ScriptedLLM, principal


def test_an_empty_setting_uses_the_built_in_seam() -> None:
    settings = get_settings()
    policy = load_component(None, AccessPolicy, settings, default=ApiKeyAccessPolicy, variable="ACCESS_POLICY")
    assert isinstance(policy, ApiKeyAccessPolicy)
    source = load_component("", DocumentSource, settings, default=UploadOnlySource, variable="DOCUMENT_SOURCE")
    assert source.name == "upload"
    structured = load_component(
        None, StructuredDataSource, settings, default=PostgresSalesSource, variable="STRUCTURED_SOURCE"
    )
    assert structured.allowed_tables


def test_a_setting_that_is_not_a_dotted_path_is_rejected() -> None:
    with pytest.raises(ComponentError, match=r"package\.module:factory"):
        load_component(
            "tests.fakes", AccessPolicy, get_settings(), default=ApiKeyAccessPolicy, variable="ACCESS_POLICY"
        )


def test_an_unimportable_module_is_rejected() -> None:
    with pytest.raises(ComponentError, match="cannot import"):
        load_component("no.such.module:policy", AccessPolicy, get_settings(), default=ApiKeyAccessPolicy, variable="X")


def test_an_object_that_does_not_implement_the_protocol_is_rejected() -> None:
    with pytest.raises(ComponentError, match="does not implement AccessPolicy"):
        load_component(
            "tests.fakes:broken_policy",
            AccessPolicy,
            get_settings(),
            default=ApiKeyAccessPolicy,
            variable="ACCESS_POLICY",
        )


def test_a_host_policy_answers_authentication() -> None:
    policy = load_component(
        "tests.fakes:tagged_policy", AccessPolicy, get_settings(), default=ApiKeyAccessPolicy, variable="ACCESS_POLICY"
    )
    assert policy.authenticate("wrong") is None
    who = policy.authenticate("tagged-token")
    assert who is not None and who.name == "tagged-user"


async def test_retrieval_filters_with_the_host_policy(corpus: dict[str, str]) -> None:
    """The search query carries the policy's predicate, so a document outside the departments is not ranked."""
    from app.db.session import get_sessionmaker
    from app.retrieval.embeddings import build_embedder
    from tests.fakes import TaggedAccessPolicy

    settings = get_settings()
    policy = TaggedAccessPolicy(settings)
    searcher = HybridSearcher(build_embedder(settings), settings, policy)
    who = Principal(name="tagged-user", departments=frozenset({"tagged"}), clearance=3)  # type: ignore[arg-type]
    async with get_sessionmaker()() as session:
        hits = await searcher.search_children(session, "make bootstrap", who, limit=10)
    # The engineering-only onboarding guide matches the question but belongs to another department.
    assert all(hit.source != "onboarding-guide.pdf" for hit in hits)


async def test_the_sql_tool_asks_the_host_source(corpus: dict[str, str]) -> None:
    from tests.fakes import WarehouseSource

    settings = get_settings()
    source = WarehouseSource(settings)
    llm = ScriptedLLM({"sql.generate": [json.dumps({"sql": "select count(*) from analytics.events"})]})
    tool = SQLTool(llm, settings, source)
    try:
        result = await tool.run("How many events?", principal("engineer", ("engineering",), "internal"))
    finally:
        await tool.close()
    assert result.error is None
    assert result.rows == [[7]]
    assert source.queries == ["SELECT COUNT(*) FROM analytics.events LIMIT 100"]
    prompt = next(m for name, m in llm.calls if name == "sql.generate")[0]["content"]
    assert "Schema `analytics`" in prompt and "analytics." in prompt


async def test_the_cache_scope_comes_from_the_policy(redis: Redis) -> None:
    from tests.fakes import TaggedAccessPolicy

    settings = get_settings()
    policy = TaggedAccessPolicy(settings)
    cache = SemanticCache(redis, settings, policy)
    who = policy.authenticate("tagged-token")
    assert who is not None
    vector = [1.0] + [0.0] * (settings.embedding_dim - 1)
    await cache.store(who, "How many days of leave do I get?", vector, {"answer": "25", "citations": []})
    hit = await cache.lookup(who, "How many days of leave do I get?", vector)
    assert hit is not None and hit.payload["answer"] == "25"
    stranger = Principal(name="someone-else", clearance=3)  # type: ignore[arg-type]
    assert await cache.lookup(stranger, "How many days of leave do I get?", vector) is None


async def test_the_sources_endpoint_reports_the_configured_seams(db: None, redis: Redis) -> None:
    settings = Settings(
        **{**get_settings().model_dump(), "document_source": "tests.fakes:example_folder"},
    )
    app = create_app()
    app.state.redis = redis
    app.state.rate_limiter = RateLimiter(redis, settings.rate_limit_per_minute)
    app.state.services = await build_services(settings, redis, llm=ScriptedLLM(), reranker=PassthroughReranker())
    transport = httpx.ASGITransport(app=app)
    async with httpx.AsyncClient(transport=transport, base_url="http://test") as http:
        info = await http.get("/api/v1/sources", headers={"X-API-Key": "key-public"})
        assert info.json()["document_source"] == "example-folder"
        assert info.json()["document_source_is_pull"] is True
        sync = await http.post("/api/v1/sources/sync", headers={"X-API-Key": "key-engineer"})
        body = sync.json()
        assert sync.status_code == 200
        assert body["seen"] == 2 and body["ingested"] == 2 and body["skipped"] == 0
        # The onboarding guide is engineering-only, so a finance caller's sync skips it.
        finance = (await http.post("/api/v1/sources/sync", headers={"X-API-Key": "key-finance"})).json()
        assert finance["seen"] == 2 and finance["skipped"] == 1 and finance["duplicates"] == 1
        again = (await http.post("/api/v1/sources/sync", headers={"X-API-Key": "key-engineer"})).json()
        assert again["duplicates"] == 2
    await app.state.services.sql_tool.close()
