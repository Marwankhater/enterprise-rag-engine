"""The client against a real socket serving the documented events, so the contract is tested, not assumed."""

from __future__ import annotations

import json
import threading
from collections.abc import Iterator
from http.server import BaseHTTPRequestHandler, HTTPServer

import pytest

from rag_client import RAGClient, RAGError

EVENTS = [
    ("status", {"step": "retrieve_context", "label": "Searching documents and data"}),
    ("token", {"text": "Refunds take "}),
    ("token", {"text": "five days [1]."}),
    ("final", {"answer": "Refunds take five days [FAQ | p. 2].", "citations": [], "refusal": None, "cached": False}),
]

RETRACTED = [
    ("token", {"text": "Refunds take 30 days [1]."}),
    ("reset", {"reason": "the draft did not pass verification"}),
    ("token", {"text": "I could not verify that."}),
    ("final", {"answer": "I could not verify that.", "citations": [], "refusal": "unverified", "cached": False}),
]


def serve(events: list[tuple[str, dict]], status: int = 200) -> Iterator[str]:
    class Handler(BaseHTTPRequestHandler):
        def do_POST(self) -> None:
            length = int(self.headers.get("Content-Length") or 0)
            body = json.loads(self.rfile.read(length) or b"{}")
            if self.headers["X-API-Key"] != "secret":
                self.send_response(401)
                self.send_header("Content-Type", "application/json")
                self.end_headers()
                self.wfile.write(json.dumps({"detail": "Invalid API key"}).encode())
                return
            if status != 200:
                self.send_response(status)
                self.send_header("Content-Type", "application/json")
                self.end_headers()
                self.wfile.write(json.dumps({"detail": "Invalid API key"}).encode())
                return
            assert body["question"]
            self.send_response(200)
            self.send_header("Content-Type", "text/event-stream")
            self.end_headers()
            for name, data in events:
                self.wfile.write(f"event: {name}\ndata: {json.dumps(data)}\n\n".encode())
            self.wfile.flush()

        def log_message(self, *args: object) -> None:
            return

    server = HTTPServer(("127.0.0.1", 0), Handler)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        yield f"http://127.0.0.1:{server.server_port}"
    finally:
        server.shutdown()
        thread.join(timeout=5)


@pytest.fixture
def url() -> Iterator[str]:
    yield from serve(EVENTS)


@pytest.fixture
def retracting_url() -> Iterator[str]:
    yield from serve(RETRACTED)


@pytest.fixture
def rejecting_url() -> Iterator[str]:
    yield from serve([], status=401)


def test_the_stream_arrives_in_order(url: str) -> None:
    events = list(RAGClient(url, "secret").stream("How long do refunds take?"))
    assert [event.name for event in events] == ["status", "token", "token", "final"]
    assert "".join(e.data["text"] for e in events if e.name == "token") == "Refunds take five days [1]."
    assert events[-1].data["answer"] == "Refunds take five days [FAQ | p. 2]."


def test_ask_returns_the_final_object(url: str) -> None:
    final = RAGClient(url, "secret").ask("How long do refunds take?")
    assert final["refusal"] is None and final["answer"].startswith("Refunds take five days")


def test_a_retracted_draft_is_visible_to_the_client(retracting_url: str) -> None:
    events = list(RAGClient(retracting_url, "secret").stream("How long do refunds take?"))
    assert "reset" in [event.name for event in events]
    final = events[-1].data
    assert final["refusal"] == "unverified"
    # What a careful client shows: the tokens after the last reset, then the final answer.
    resets = [n for n, event in enumerate(events) if event.name == "reset"]
    after_reset = "".join(e.data["text"] for e in events[resets[0] :] if e.name == "token")
    assert after_reset == final["answer"]


def test_an_error_status_becomes_a_typed_error(rejecting_url: str) -> None:
    with pytest.raises(RAGError) as caught:
        RAGClient(rejecting_url, "wrong").ask("anything")
    assert caught.value.status == 401
    assert "Invalid API key" in str(caught.value)


def test_an_unreachable_engine_is_a_typed_error() -> None:
    with pytest.raises(RAGError) as caught:
        RAGClient("http://127.0.0.1:1", "secret").ask("anything")
    assert caught.value.status == 0
