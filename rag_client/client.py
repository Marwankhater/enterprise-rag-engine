"""A small client for the engine's HTTP contract, with nothing to install beyond the standard library.

    from rag_client import RAGClient

    client = RAGClient("http://localhost:8000", api_key=os.environ["RAG_API_KEY"])
    print(client.ask("How long do refunds take?")["answer"])

The event stream is documented in docs/api.md. `stream()` yields events as they arrive; `ask()` reads
to the final event and returns it.
"""

from __future__ import annotations

import json
import mimetypes
import urllib.error
import urllib.parse
import urllib.request
import uuid
from collections.abc import Iterator
from dataclasses import dataclass
from pathlib import Path
from typing import Any


class RAGError(RuntimeError):
    """A request failed. `status` is the HTTP status, or 0 when the connection itself failed."""

    def __init__(self, message: str, status: int = 0) -> None:
        super().__init__(message)
        self.status = status


@dataclass(frozen=True)
class Event:
    name: str
    data: dict[str, Any]


class RAGClient:
    def __init__(self, base_url: str, api_key: str, *, timeout: float = 120.0) -> None:
        # urlopen honours any scheme it knows, so a base_url of file:// would read a local path
        # instead of calling the engine. Only the two schemes this client speaks get through.
        scheme = urllib.parse.urlsplit(base_url).scheme.lower()
        if scheme not in ("http", "https"):
            raise ValueError(f"base_url must be http or https, got {scheme or 'no scheme'!r}: {base_url!r}")
        self.base_url = base_url.rstrip("/")
        self.api_key = api_key
        self.timeout = timeout

    # transport ---------------------------------------------------------------------------------
    def _request(
        self,
        method: str,
        path: str,
        *,
        body: dict[str, Any] | None = None,
        stream: bool = False,
    ) -> Any:
        data = json.dumps(body).encode() if body is not None else None
        request = urllib.request.Request(f"{self.base_url}{path}", data=data, method=method)
        request.add_header("X-API-Key", self.api_key)
        if data is not None:
            request.add_header("Content-Type", "application/json")
        if stream:
            request.add_header("Accept", "text/event-stream")
        try:
            response = urllib.request.urlopen(request, timeout=self.timeout)  # nosec B310 - scheme checked in __init__
        except urllib.error.HTTPError as exc:
            raise RAGError(_detail(exc), exc.code) from exc
        except urllib.error.URLError as exc:
            raise RAGError(f"could not reach {self.base_url}: {exc.reason}") from exc
        if stream:
            return response
        with response:
            return json.loads(response.read() or b"{}")

    # endpoints ---------------------------------------------------------------------------------
    def stream(self, question: str, session_id: str | None = None) -> Iterator[Event]:
        """Events of one answer, in order: status, token, reset, final (or error)."""
        response = self._request(
            "POST",
            "/api/v1/chat",
            body={"question": question, "session_id": session_id, "stream": True},
            stream=True,
        )
        name: str | None = None
        with response:
            for raw in response:
                line = raw.decode("utf-8").rstrip("\r\n")
                if line.startswith("event:"):
                    name = line.split(":", 1)[1].strip()
                elif line.startswith("data:") and name:
                    payload = json.loads(line.split(":", 1)[1].strip() or "{}")
                    yield Event(name, payload)
                    if name in ("final", "error"):
                        name = None

    def ask(self, question: str, session_id: str | None = None) -> dict[str, Any]:
        """The final object of one answer: answer, citations, intent, refusal, usage, timings."""
        final: dict[str, Any] | None = None
        for event in self.stream(question, session_id):
            if event.name == "error":
                raise RAGError(event.data.get("detail", "stream failed"))
            if event.name == "final":
                final = event.data
        if final is None:
            raise RAGError("the stream ended without a final event")
        return final

    def history(self, session_id: str) -> list[dict[str, Any]]:
        return self._request("GET", f"/api/v1/chat/{session_id}/history")

    def ingest(
        self,
        path: str | Path,
        *,
        access_level: str = "internal",
        department_id: str | None = None,
    ) -> dict[str, Any]:
        """Upload one file. Ingestion runs on the worker, so poll `job(job_id)` for the result."""
        path = Path(path)
        boundary = uuid.uuid4().hex
        fields = {"access_level": access_level}
        if department_id is not None:
            fields["department_id"] = department_id
        body = _multipart(boundary, fields, path)
        request = urllib.request.Request(f"{self.base_url}/api/v1/ingest", data=body, method="POST")
        request.add_header("X-API-Key", self.api_key)
        request.add_header("Content-Type", f"multipart/form-data; boundary={boundary}")
        try:
            with urllib.request.urlopen(request, timeout=self.timeout) as response:  # nosec B310 - scheme checked in __init__
                return json.loads(response.read())
        except urllib.error.HTTPError as exc:
            raise RAGError(_detail(exc), exc.code) from exc

    def job(self, job_id: str) -> dict[str, Any]:
        return self._request("GET", f"/api/v1/ingest/{job_id}")

    def feedback(self, message_id: str, rating: int, comment: str | None = None) -> None:
        self._request("POST", "/api/v1/feedback", body={"message_id": message_id, "rating": rating, "comment": comment})

    def sources(self) -> dict[str, Any]:
        return self._request("GET", "/api/v1/sources")

    def sync_sources(self) -> dict[str, Any]:
        return self._request("POST", "/api/v1/sources/sync")

    def ready(self) -> dict[str, Any]:
        return self._request("GET", "/health/ready")


def _detail(exc: urllib.error.HTTPError) -> str:
    try:
        return json.loads(exc.read()).get("detail", exc.reason)
    except Exception:
        return str(exc.reason)


def _multipart(boundary: str, fields: dict[str, str], path: Path) -> bytes:
    parts: list[bytes] = []
    for name, value in fields.items():
        parts.append(f'--{boundary}\r\nContent-Disposition: form-data; name="{name}"\r\n\r\n{value}\r\n'.encode())
    content_type = mimetypes.guess_type(path.name)[0] or "application/octet-stream"
    parts.append(
        (
            f'--{boundary}\r\nContent-Disposition: form-data; name="file"; filename="{path.name}"\r\n'
            f"Content-Type: {content_type}\r\n\r\n"
        ).encode()
    )
    parts.append(path.read_bytes())
    parts.append(f"\r\n--{boundary}--\r\n".encode())
    return b"".join(parts)
