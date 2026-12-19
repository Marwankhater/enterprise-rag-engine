"""A service that answers its users' questions from the engine instead of from its own database.

The engine is one dependency with one URL and one key. This file is the whole integration: no
imports from the engine's internals, no database access, no prompt of its own.

    RAG_BASE_URL=http://rag:8000 RAG_API_KEY=... uvicorn docs.integrate_into_service:app
"""

from __future__ import annotations

import os
from collections.abc import AsyncIterator
from typing import Any

from fastapi import FastAPI, HTTPException
from fastapi.responses import StreamingResponse
from pydantic import BaseModel

from rag_client import RAGClient, RAGError

client = RAGClient(
    os.environ.get("RAG_BASE_URL", "http://localhost:8000"),
    os.environ.get("RAG_API_KEY", ""),
)

app = FastAPI(title="Support desk")


class Question(BaseModel):
    question: str
    session_id: str | None = None


@app.get("/help/answer")
def answer(question: str) -> dict[str, Any]:
    """One question, one answer with the sources it came from."""
    try:
        final = client.ask(question)
    except RAGError as exc:
        raise HTTPException(status_code=502, detail=f"knowledge engine: {exc}") from exc
    return {
        "answer": final["answer"],
        "sources": [{"title": c["title"], "page": c["page"]} for c in final["citations"]],
        "refused": final["refusal"] is not None,
    }


@app.post("/help/stream")
def stream(body: Question) -> StreamingResponse:
    """The same, forwarded to the browser as it is written."""

    def forward() -> AsyncIterator[bytes]:
        for event in client.stream(body.question, body.session_id):
            if event.name == "token":
                yield event.data["text"].encode()
            elif event.name == "reset":
                yield b"\n[draft retracted]\n"
            elif event.name == "final" and event.data["refusal"]:
                yield event.data["answer"].encode()

    return StreamingResponse(forward(), media_type="text/plain")
