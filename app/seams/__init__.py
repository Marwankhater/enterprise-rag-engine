"""The three seams a host project plugs into.

Everything behind these interfaces is the engine's business: the tables, the retrieval SQL, the
graph, the prompts. A project that embeds this engine supplies at most three things, each through
an environment variable that names a factory:

  ACCESS_POLICY      how a request is authenticated and what it may read
  DOCUMENT_SOURCE    where documents come from (the HTTP upload endpoint is the built-in default)
  STRUCTURED_SOURCE  the SQL database the Text-to-SQL tool may read, and its schema

A factory takes the Settings object and returns an object implementing the protocol. Nothing in
app/ imports a host project's code; the host project is named only in configuration.
"""

from __future__ import annotations

from app.seams.base import AccessPolicy, DocumentSource, SourceDocument, StructuredDataSource

__all__ = ["AccessPolicy", "DocumentSource", "SourceDocument", "StructuredDataSource"]
