"""Protocols for the three seams, plus the document a source hands to the pipeline."""

from __future__ import annotations

from collections.abc import AsyncIterator
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Protocol, runtime_checkable

from app.core.config import Principal


@dataclass(frozen=True)
class SourceDocument:
    """One document for ingestion: a file on disk plus the access rules it is indexed under."""

    path: Path
    title: str
    source: str
    department_id: str | None = None
    access_level: int = 0


@runtime_checkable
class DocumentSource(Protocol):
    """Where documents come from. Implement `documents` to point the engine at another store.

    The engine downloads or exports each document to a local path, then parses, chunks and embeds
    it exactly as it does for an upload. `source` is what citations show, so use something a reader
    can recognise: a path, a URL, a page id.
    """

    name: str

    def documents(self) -> AsyncIterator[SourceDocument]: ...


@runtime_checkable
class AccessPolicy(Protocol):
    """Who is calling, what they may read, and how that is expressed to the database.

    `sql_filter` is spliced into both retrieval queries, so a rule that is not expressible as SQL
    there has to be enforced by `can_read` and by `cache_scope` alone. The alias is the chunk table
    in the candidate query and the document table in the parent query; both carry
    `department_id` and `access_level`.
    """

    name: str

    def authenticate(self, raw_key: str) -> Principal | None:
        """The caller behind an API key, or None when the key is unknown."""

    def sql_filter(self, alias: str) -> str: ...

    def sql_params(self, principal: Principal) -> dict[str, Any]: ...

    def can_read(self, principal: Principal, *, department_id: str | None, access_level: int) -> bool: ...

    def cache_scope(self, principal: Principal) -> str:
        """Answers are cached per scope; two callers with the same scope share cached answers."""


@runtime_checkable
class StructuredDataSource(Protocol):
    """The SQL database the Text-to-SQL tool may read, and the schema description the model sees."""

    name: str
    schema: str
    allowed_tables: list[str]
    max_rows: int

    def describe(self) -> str:
        """Tables, columns and value domains, in the prompt that asks the model for SQL."""

    def allowed_for(self, principal: Principal) -> bool:
        """Whether this caller may query the database at all."""

    async def execute(self, sql: str) -> tuple[list[str], list[list[Any]]]:
        """Run an already-validated single SELECT and return column names and rows."""

    async def close(self) -> None: ...
