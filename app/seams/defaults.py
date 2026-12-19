"""The built-in implementations of the three seams.

They reproduce what the engine has always done: API keys in an environment variable, documents
arriving through the upload endpoint, and the bundled sales schema behind a read-only role. A host
project replaces one by naming its own factory in the environment.
"""

from __future__ import annotations

import hmac
from collections.abc import AsyncIterator
from typing import Any

from sqlalchemy import text
from sqlalchemy.ext.asyncio import AsyncEngine, create_async_engine

from app.core.config import AccessLevel, Principal, Settings, hash_api_key
from app.seams.base import SourceDocument


class ApiKeyAccessPolicy:
    """API keys from API_KEYS, clearance levels, and department membership.

    The key table is parsed once, at construction, so a request costs one SHA-256 and one compare.
    """

    name = "api-keys"

    def __init__(self, settings: Settings) -> None:
        self.settings = settings
        self._principals = settings.principals()

    def authenticate(self, raw_key: str) -> Principal | None:
        digest = hash_api_key(raw_key)
        for known, principal in self._principals.items():
            if hmac.compare_digest(known, digest):
                return principal
        return None

    def sql_filter(self, alias: str = "c") -> str:
        return (
            f"{alias}.access_level <= :clearance "
            f"and ({alias}.department_id is null or {alias}.department_id = any(:departments))"
        )

    def sql_params(self, principal: Principal) -> dict[str, Any]:
        return {"clearance": int(principal.clearance), "departments": sorted(principal.departments)}

    def can_read(self, principal: Principal, *, department_id: str | None, access_level: int) -> bool:
        return access_level <= principal.clearance and (department_id is None or department_id in principal.departments)

    def cache_scope(self, principal: Principal) -> str:
        return principal.scope_key


class UploadOnlySource:
    """No pull source: documents arrive through POST /ingest. This is the default."""

    name = "upload"

    def __init__(self, settings: Settings | None = None) -> None:
        self.settings = settings

    async def documents(self) -> AsyncIterator[SourceDocument]:
        return
        yield  # pragma: no cover - an async generator that never yields


SALES_SCHEMA_DOC = """Schema `sales` (PostgreSQL). Monetary values are USD.
customers(id, name, country, region 'US'|'EU', plan 'Starter'|'Pro'|'Enterprise', seats, created_at date)
products(id, sku, name, category, unit_price)
orders(id, customer_id -> customers.id, order_date date, billing 'monthly'|'annual',
       status 'paid'|'refunded'|'cancelled', total)
order_items(id, order_id -> orders.id, product_id -> products.id, quantity, unit_price)
Revenue means the sum of orders.total where status = 'paid'."""


class PostgresSalesSource:
    """The sales schema behind a role that can only SELECT from it.

    Queries run in a read-only transaction with a statement timeout, so even a query that slipped
    past the parser cannot write or hold a lock for long.
    """

    name = "postgres-sales"

    def __init__(self, settings: Settings, engine: AsyncEngine | None = None) -> None:
        self.settings = settings
        self.schema = settings.sql_schema
        self.allowed_tables = list(settings.sql_allowed_tables)
        self.max_rows = settings.sql_max_rows
        url = settings.sql_tool_database_url or settings.database_url
        self.engine = engine or create_async_engine(url, pool_size=3, max_overflow=2, pool_pre_ping=True)

    def describe(self) -> str:
        return SALES_SCHEMA_DOC

    def allowed_for(self, principal: Principal) -> bool:
        return principal.clearance >= AccessLevel.INTERNAL

    async def execute(self, sql: str) -> tuple[list[str], list[list[Any]]]:
        async with self.engine.connect() as conn:
            await conn.execute(text("set transaction read only"))
            await conn.execute(text(f"set local statement_timeout = {int(self.settings.sql_timeout_ms)}"))
            result = await conn.execute(text(sql))
            columns = list(result.keys())
            rows = [list(r) for r in result.fetchall()]
            await conn.rollback()
        return columns, rows

    async def close(self) -> None:
        await self.engine.dispose()


__all__ = ["SALES_SCHEMA_DOC", "ApiKeyAccessPolicy", "PostgresSalesSource", "UploadOnlySource"]
