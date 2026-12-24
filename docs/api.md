# HTTP contract

This is the interface another service codes against. It is versioned in the path (`/api/v1`) and
changes only in additive ways inside a version: new fields and new event types may appear, existing
ones keep their meaning.

Everything is JSON over HTTP. Authentication is a key in the `X-API-Key` header on every endpoint
except the two health checks. The key decides which departments and clearance the caller has, so
the same URL returns different documents to different keys.

## Asking a question

`POST /api/v1/chat`

```json
{"question": "How long do refunds take?", "session_id": "optional-existing-session", "stream": true}
```

| Field | |
|---|---|
| `question` | 1 to 2000 characters |
| `session_id` | continue an earlier conversation. Omit to start one; the response carries the id |
| `stream` | `true` (default) answers as Server-Sent Events, `false` answers with one JSON body |

### The event stream

Each event has a name and a JSON payload. A client reads them in order and may ignore any it does
not handle.

| Event | Payload | Meaning |
|---|---|---|
| `status` | `{"step": "...", "label": "..."}` | progress. `step` is one of `rewrite_query`, `route_intent`, `retrieve_context`, `grade_context`, `generate_with_citations`, `verify_hallucination`, `refuse`, or `cache_hit` |
| `token` | `{"text": "..."}` | a piece of the answer. Append it |
| `reset` | `{"reason": "..."}` | discard everything received so far for this request. A draft that failed verification is being replaced |
| `final` | see below | the request is complete. This payload is authoritative |
| `error` | `{"detail": "...", "request_id": "..."}` | the request failed after the stream started |

The answer is streamed as it is written, so `token` events arrive before verification has run. A
draft that fails verification is retracted with `reset` and replaced by a refusal or a corrected
answer. Anything a reader keeps must therefore come from `final.answer`, not from the tokens.

`final` carries:

```json
{
  "session_id": "b1f...",
  "message_id": "0d5...",
  "answer": "Refunds are processed within 5 to 7 business days [FAQ | p. 2].",
  "citations": [{"label": "[FAQ | p. 2]", "title": "Product FAQ", "source": "product-faq.txt",
                 "page": 2, "section": "Refunds", "parent_id": "9c1..."}],
  "intent": "unstructured_rag",
  "refusal": null,
  "cached": false,
  "latency_ms": 2140.5,
  "usage": {"input_tokens": 3120, "output_tokens": 96}
}
```

`refusal` is null when the engine answered, and otherwise one of `out_of_scope`, `not_found`,
`unverified`, `error`. A refusal is a normal answer: `answer` holds the sentence to show, and
`citations` is empty. The time spent in each stage is written to the server log with the request id and
is not part of the answer, because search time can say something about documents the caller may not
read ([existence-leak.md](existence-leak.md)).

With `"stream": false` the body is the same object as `final`, plus the same fields.

### Other endpoints

| Method | Path | Body | Answer |
|---|---|---|---|
| `GET` | `/api/v1/chat/{session_id}/history` | | `[{"id", "role", "content", "meta", "created_at"}]` |
| `POST` | `/api/v1/ingest` | multipart: `file`, `access_level`, `department_id` | `{"job_id", "status", ...}` with status 202 |
| `GET` | `/api/v1/ingest/{job_id}` | | the same job object; `status` is `queued`, `running`, `done`, `duplicate` or `failed` |
| `POST` | `/api/v1/feedback` | `{"message_id": "...", "rating": 1 or -1, "comment": "optional"}` | status 201 |
| `GET` | `/api/v1/sources` | | which seam implementations this instance runs |
| `POST` | `/api/v1/sources/sync` | | `{"seen", "ingested", "duplicates", "skipped", "failed"}` for the configured document source |
| `GET` | `/health`, `/health/ready` | | liveness, and readiness of PostgreSQL and Redis |

### Errors

| Status | When |
|---|---|
| 401 | missing or unknown API key |
| 403 | the key may not ingest, or the requested access level or department is above its own |
| 404 | the session, job or message does not belong to the caller |
| 413 | the upload is larger than `MAX_UPLOAD_MB` |
| 415 | the file type is not one of PDF, DOCX, Markdown or text |
| 429 | more than `RATE_LIMIT_PER_MINUTE` requests in the current minute. `Retry-After: 60` |
| 500 | unhandled error. `X-Request-ID` matches the log line |

### Calling it from Python

`rag_client` wraps this contract with the standard library only.

```python
from rag_client import RAGClient

client = RAGClient("http://localhost:8000", api_key="...")
for event in client.stream("How long do refunds take?"):
    if event.name == "token":
        print(event.data["text"], end="", flush=True)
    elif event.name == "reset":
        print("\n(draft retracted)", end="", flush=True)
    elif event.name == "final":
        answer, citations = event.data["answer"], event.data["citations"]
```

`client.ask(...)` does the same without streaming and returns the final object. `docs/integrate_into_service.py`
shows a service that calls the engine and returns the answer with its citations.
