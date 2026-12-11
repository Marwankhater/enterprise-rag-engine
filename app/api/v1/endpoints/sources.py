"""The configured seams, and a way to pull documents from a document source.

A host project that sets DOCUMENT_SOURCE gets one call that syncs its store into the index. Files
arriving through POST /ingest are the other path, and both end in the same pipeline.
"""

from __future__ import annotations

import logging
from typing import Annotated

from fastapi import APIRouter, Depends
from pydantic import BaseModel

from app.api.v1.deps import Services, get_services
from app.core.config import AccessLevel, Principal
from app.core.security import rate_limited, require_ingest
from app.ingestion.pipeline import ingest_file

router = APIRouter(prefix="/sources", tags=["sources"])
log = logging.getLogger(__name__)


class SourceInfo(BaseModel):
    access_policy: str
    document_source: str
    structured_source: str
    document_source_is_pull: bool


class SyncResult(BaseModel):
    source: str
    seen: int = 0
    ingested: int = 0
    duplicates: int = 0
    skipped: int = 0
    failed: int = 0
    documents: list[str] = []


@router.get("", response_model=SourceInfo, summary="Which seam implementations this instance runs")
async def sources(
    principal: Annotated[Principal, Depends(rate_limited)],
    services: Annotated[Services, Depends(get_services)],
) -> SourceInfo:
    return SourceInfo(
        access_policy=services.access_policy.name,
        document_source=services.document_source.name,
        structured_source=services.structured_source.name,
        document_source_is_pull=services.document_source.name != "upload",
    )


@router.post(
    "/sync",
    response_model=SyncResult,
    summary="Ingest everything the configured document source lists",
)
async def sync(
    principal: Annotated[Principal, Depends(require_ingest)],
    _: Annotated[Principal, Depends(rate_limited)],
    services: Annotated[Services, Depends(get_services)],
) -> SyncResult:
    """A document the caller could not read themselves is skipped, not indexed on their behalf."""
    result = SyncResult(source=services.document_source.name)
    if services.document_source.name == "upload":
        return result
    async for document in services.document_source.documents():
        result.seen += 1
        if document.access_level > principal.clearance or (
            document.department_id is not None and document.department_id not in principal.departments
        ):
            result.skipped += 1
            continue
        try:
            async with services.sessions() as session:
                outcome = await ingest_file(
                    session,
                    services.embedder,
                    services.settings,
                    document.path,
                    source=document.source,
                    department_id=document.department_id,
                    access_level=int(AccessLevel(document.access_level)),
                    title=document.title,
                )
        except Exception:
            log.exception("source document failed", extra={"source": document.source})
            result.failed += 1
            continue
        if outcome.duplicate:
            result.duplicates += 1
        else:
            result.ingested += 1
            result.documents.append(outcome.document_id)
    if result.ingested:
        await services.cache.invalidate()
    log.info("source sync", extra=result.model_dump(exclude={"documents"}))
    return result
