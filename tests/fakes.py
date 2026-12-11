"""Seam implementations a test can name by dotted path, the way a host project would."""

from __future__ import annotations

from collections.abc import AsyncIterator
from typing import Any, ClassVar

from app.core.config import AccessLevel, Principal, Settings, hash_api_key
from app.seams.base import SourceDocument
from tests.conftest import EXAMPLES


class TaggedAccessPolicy:
    """Authentication by a single token, and read rules from a label rather than a clearance number.

    Deliberately not the built-in policy: the point of the test is that the engine asks the policy.
    """

    name = "tagged"

    def __init__(self, settings: Settings) -> None:
        self.settings = settings
        self.token = "tagged-token"

    def authenticate(self, raw_key: str) -> Principal | None:
        if raw_key != self.token:
            return None
        return Principal(name="tagged-user", departments=frozenset({"tagged"}), clearance=AccessLevel.CONFIDENTIAL)

    def sql_filter(self, alias: str = "c") -> str:
        return f"{alias}.access_level <= :clearance and {alias}.department_id = any(:departments)"

    def sql_params(self, principal: Principal) -> dict[str, Any]:
        return {"clearance": int(principal.clearance), "departments": sorted(principal.departments)}

    def can_read(self, principal: Principal, *, department_id: str | None, access_level: int) -> bool:
        return department_id in principal.departments and access_level <= principal.clearance

    def cache_scope(self, principal: Principal) -> str:
        return f"tagged:{hash_api_key(principal.name)[:8]}"


class WarehouseSource:
    """A structured source that answers from a dict, with its own schema description."""

    name = "warehouse"
    schema = "analytics"
    allowed_tables: ClassVar[list[str]] = ["events"]
    max_rows = 100

    def __init__(self, settings: Settings | None = None) -> None:
        self.settings = settings
        self.queries: list[str] = []

    def describe(self) -> str:
        return "Schema `analytics`. events(id, name, occurred_at date, count)"

    def allowed_for(self, principal: Principal) -> bool:
        return principal.clearance >= AccessLevel.INTERNAL

    async def execute(self, sql: str) -> tuple[list[str], list[list[Any]]]:
        self.queries.append(sql)
        return ["events"], [[7]]

    async def close(self) -> None:
        return None


class ExampleFolderSource:
    """A pull source over the bundled example corpus."""

    name = "example-folder"

    def __init__(self, settings: Settings | None = None) -> None:
        self.settings = settings

    async def documents(self) -> AsyncIterator[SourceDocument]:
        yield SourceDocument(
            path=EXAMPLES / "product-faq.txt",
            title="Product FAQ",
            source="examples/product-faq.txt",
            department_id=None,
            access_level=int(AccessLevel.PUBLIC),
        )
        # Above a public caller's clearance, so a sync by that caller has to skip it.
        yield SourceDocument(
            path=EXAMPLES / "onboarding-guide.pdf",
            title="Onboarding",
            source="examples/onboarding-guide.pdf",
            department_id="engineering",
            access_level=int(AccessLevel.INTERNAL),
        )


class NotAPolicy:
    """Implements nothing the AccessPolicy protocol asks for."""

    name = "broken"


def tagged_policy(settings: Settings) -> TaggedAccessPolicy:
    return TaggedAccessPolicy(settings)


def warehouse(settings: Settings) -> WarehouseSource:
    return WarehouseSource(settings)


def example_folder(settings: Settings) -> ExampleFolderSource:
    return ExampleFolderSource(settings)


def broken_policy(settings: Settings) -> NotAPolicy:
    return NotAPolicy()
