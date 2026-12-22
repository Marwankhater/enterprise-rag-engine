# Enterprise RAG Engine

[![ci](https://github.com/Marwankhater/enterprise-rag-engine/actions/workflows/ci_eval.yml/badge.svg)](https://github.com/Marwankhater/enterprise-rag-engine/actions/workflows/ci_eval.yml)
![Python](https://img.shields.io/badge/Python-3.12-3776AB?logo=python&logoColor=white)
![PostgreSQL](https://img.shields.io/badge/PostgreSQL-pgvector-4169E1?logo=postgresql&logoColor=white)
![License](https://img.shields.io/badge/License-MIT-green)

A question-answering service for company knowledge. It answers from documents (PDF, Word,
Markdown, text) and from a SQL database in the same conversation, and only ever uses what the person
asking is allowed to see. Every answer cites its sources and is checked against them before it is
sent; when the evidence is not there, it says so instead of guessing.

The whole stack runs on free components: local embedding and reranking models, PostgreSQL, Redis,
Celery, and any OpenAI-compatible model endpoint (the Groq free tier by default, or a local Ollama).

## Architecture

```mermaid
flowchart TB
    U([Client]) -->|X-API-Key| API

    subgraph API[FastAPI]
        AUTH["Auth, rate limit,<br/>RBAC context"] --> CACHE{"Semantic cache<br/>cosine 0.95 or more<br/>per permission scope"}
    end

    CACHE -->|hit| U
    CACHE -->|miss| G

    subgraph G[LangGraph agent]
        RW[rewrite_query] --> RT[route_intent]
        RT --> RC[retrieve_context]
        RC --> GR[grade_context]
        GR -->|not enough, retry| RW
        GR --> GEN[generate_with_citations]
        GEN --> VER[verify_hallucination]
        VER -->|unsupported claim| GEN
    end

    RC --> HS["Hybrid search<br/>pgvector HNSW + tsvector GIN<br/>RRF, RBAC in WHERE"]
    HS --> RR["Cross-encoder reranker<br/>bge-reranker, fine-tunable"]
    RC --> SQL["Read-only Text-to-SQL<br/>AST validation, reader role"]

    subgraph PG[PostgreSQL]
        DOCS[("documents, parent<br/>and child chunks")]
        SALES[("sales schema")]
        LOGS[("chat, feedback, audit")]
    end
    HS --- DOCS
    SQL --- SALES
    G -.->|"SSE: steps, then the verified answer"| U

    UP([Upload]) --> ING["POST /ingest"] --> Q[("Redis broker")] --> W["Celery worker<br/>parse, chunk, embed"] --> DOCS
    LOGS -.->|"ratings"| TR["train_reranker.py"] -.-> RR
    G -.->|OpenTelemetry| OBS["Langfuse or any OTLP backend"]
```

## What it does

| Capability | How |
|---|---|
| Layout-aware ingestion | PDF headings from font sizes, tables kept whole as Markdown, DOCX heading styles and tables, page numbers kept for citations |
| Parent and child chunks | Children of about 300 tokens are searched; their parent section of about 1500 tokens is what the model reads |
| Hybrid retrieval | Dense (pgvector HNSW, cosine) and sparse (PostgreSQL full text, GIN) fused with Reciprocal Rank Fusion in one SQL query |
| Document-level access control | Department and clearance level on every chunk, filtered inside the retrieval query |
| Reranking | Cross-encoder (`BAAI/bge-reranker-base` or a local fine-tuned checkpoint) on the top candidates |
| Structured data | Text-to-SQL over a sales schema, behind four independent safety layers |
| Agent | LangGraph state machine that rewrites follow-ups, routes between documents and SQL, grades the evidence, retries with a new query, cites, and verifies claims |
| Streaming | Server-Sent Events: progress for each step, then the answer once it has passed verification |
| Semantic cache | Redis Stack vector search, scoped by permission set and invalidated on every ingest |
| Observability | JSON logs with request and trace ids, OpenTelemetry spans with model token usage, Langfuse compatible |
| Evaluation | 62-case golden set, retrieval metrics on every push, Ragas faithfulness and context recall as a CI gate |
| Active learning | Answer ratings are stored with the passages used, and become training data for the reranker |

## Design decisions

**Access control is part of retrieval, not a filter after it.** Each child chunk carries its
document's `department_id` and `access_level`, and both candidate queries (dense and sparse) filter
on them in `WHERE`, so a chunk the user cannot see never reaches the ranking or the model. An HNSW
index applies such a filter only after it has found the nearest rows, which can leave fewer results
than asked for. pgvector's `hnsw.iterative_scan` keeps the scan going until enough rows pass.

**A refusal does not reveal that a restricted document exists.** Asking about something you
cannot read gets the same reply as asking about something that is not in the corpus. The length of a
result list can give the same thing away, which is [measured below](#what-a-short-result-list-gives-away).

**The answer streams while it is written, and a rejected draft is retracted.** Generation streams
through the graph as custom events, so the first token reaches the reader in about a second instead
of after verification. Verification then runs on the finished text; a draft that fails it is
retracted with a `reset` event and replaced by a refusal or a corrected answer. Clients take the
answer from the final event, so a claim that was withdrawn is never what they keep.

**Verification is two checks.** A cheap one first: every number in the answer must appear in the
sources. Then a model check of each claim. An unsupported claim triggers one regeneration with the
claims listed; if it still fails, the reply is a refusal.

**Text-to-SQL never trusts the model.** (1) `sqlglot` parses the query and only a single `SELECT`
over the allow-listed `sales` tables passes, with no `SELECT INTO`, row locks, `pg_*` functions or
table functions, and a `LIMIT` is forced on. (2) It runs as `rag_reader`, a role that can only
`SELECT` from the sales schema. (3) That role defaults to read-only transactions and the session
sets `READ ONLY` too. (4) A statement timeout bounds every query. The test suite runs a list of
attacks against layer 1, and checks that the role alone already refuses writes.

**The cache is scoped by permissions.** Two people with the same clearance and departments share
cached answers; anyone else never sees them, even for the same question. Each ingest bumps an epoch
so older answers stop matching. Only first-turn questions are cached, because a follow-up depends
on the conversation before it.

**Free by default.** Embeddings (`intfloat/multilingual-e5-small`, Arabic and English) and the
reranker run locally on CPU, so documents never leave the server for indexing. The chat model is
any OpenAI-compatible endpoint, and the code paths that need a model are the only ones that cost
anything.

## Use it as a component

The engine is meant to be dropped into another project, not forked. Three things are yours to supply,
and nothing inside `app/` has to change:

| Environment variable | Protocol in `app/seams/base.py` | What it decides |
|---|---|---|
| `ACCESS_POLICY` | `AccessPolicy` | How a key becomes a caller, and what that caller may read. `sql_filter(alias)` returns the SQL predicate that goes into both retrieval queries, `can_read` the same rule in Python, `cache_scope` the partition answers are cached in |
| `DOCUMENT_SOURCE` | `DocumentSource` | Where documents come from. `documents()` yields a local path, a title, a citation label and the access rules for each one; `POST /api/v1/sources/sync` ingests them all |
| `STRUCTURED_SOURCE` | `StructuredDataSource` | The SQL database the Text-to-SQL tool may read: `describe()` is the schema the model sees, `execute(sql)` runs an already-validated SELECT |

Each value is `package.module:factory`. The factory takes the settings object, and the object is
checked against the protocol at startup, so a wrong path or a missing method fails the first boot
with the attribute named. Leaving a variable empty uses the built-in: API keys with clearance levels
and departments, upload-only documents, and the bundled sales schema.

A policy for a project whose permissions come from its own table:

```python
# myproject/rag.py
from app.core.config import Principal


class MyAccessPolicy:
    name = "my-project"

    def __init__(self, settings):
        self.settings = settings

    def authenticate(self, raw_key):
        row = my_sessions.lookup(raw_key)  # your own store
        return Principal(name=row.user, departments=frozenset(row.teams), clearance=row.level) if row else None

    def sql_filter(self, alias="c"):
        return f"{alias}.tenant_id = :tenant and {alias}.access_level <= :clearance"

    def sql_params(self, principal):
        return {
            "tenant": principal.departments and next(iter(principal.departments)),
            "clearance": int(principal.clearance),
        }

    def can_read(self, principal, *, department_id, access_level):
        return department_id in principal.departments and access_level <= principal.clearance

    def cache_scope(self, principal):
        return f"{principal.name}:{int(principal.clearance)}"
```

```bash
ACCESS_POLICY=myproject.rag:MyAccessPolicy
```

The HTTP contract is in [docs/api.md](docs/api.md), and `rag_client` implements it with the standard
library alone, so a caller needs no dependency:

```python
from rag_client import RAGClient

client = RAGClient("http://rag:8000", api_key=os.environ["RAG_API_KEY"])
final = client.ask("How long do refunds take?")
print(final["answer"], final["citations"])
```

### Ten minutes from clone to an answer against your own data

1. Start the stack. Nothing is ingested and no sample data is created.

    ```bash
    git clone https://github.com/Marwankhater/enterprise-rag-engine && cd enterprise-rag-engine
    cp .env.example .env      # set POSTGRES_PASSWORD, SQL_READER_PASSWORD, LLM_API_KEY, API_KEYS
    docker compose up -d --build
    curl -s localhost:8000/health/ready
    ```

2. Ingest a document of your own. Any PDF, DOCX, Markdown or text file, with the clearance and
department that should be able to read it.

    ```bash
    KEY=<one of the keys in API_KEYS>
    curl -s -H "X-API-Key: $KEY" -F file=@handbook.pdf -F access_level=internal -F department_id=engineering \
      localhost:8000/api/v1/ingest
    ```

3. Ask a question about it, and watch the answer stream.

    ```bash
    curl -N -H "X-API-Key: $KEY" -H "Content-Type: application/json" \
      -d '{"question": "How many days of parental leave do I get?"}' localhost:8000/api/v1/chat
    ```

4. Point it at your own databases, if the defaults are not what you want.

    ```bash
    DATABASE_URL=postgresql://user:pass@your-db:5432/rag \
    REDIS_URL=redis://your-redis:6379/0 docker compose up -d api worker
    ```

The retrieval needs the pgvector extension; `docker/postgres-init.sql` and the first migration create
it, and any PostgreSQL 15 or newer with `vector` installed works. If your documents live somewhere
else, implement `DocumentSource` and call `/api/v1/sources/sync` instead of uploading. The bundled
corpus is optional: `docker compose --profile demo up demo`.

## Quick start

```bash
cp .env.example .env    # set POSTGRES_PASSWORD, SQL_READER_PASSWORD, LLM_API_KEY, API_KEYS
docker compose up -d --build
```

`migrate` applies the migrations. To load the sample corpus and the sample sales data instead of your
own, `docker compose --profile demo up demo`. Then:

```bash
curl -N http://localhost:8000/api/v1/chat \
  -H "X-API-Key: <a key from API_KEYS>" -H "Content-Type: application/json" \
  -d '{"question": "How many refunded orders did we have in Q1 2026, and what is the refund window?"}'
```

```text
event: status   data: {"step": "rewrite_query", "label": "Understanding the question"}
event: status   data: {"step": "route_intent", "label": "Choosing sources"}
event: status   data: {"step": "retrieve_context", "label": "Searching documents and data"}
...
event: token    data: {"text": "There were "}
event: final    data: {"message_id": "...", "citations": [...], "intent": "hybrid_both", ...}
```

Self-hosted Langfuse: `docker compose --profile observability up -d` (fill the Langfuse values in
`.env` first), or point `LANGFUSE_HOST` and the keys at Langfuse Cloud.

### API

| Method | Path | |
|---|---|---|
| `POST` | `/api/v1/chat` | Ask a question. SSE by default, JSON with `"stream": false`. Pass `session_id` to continue a conversation |
| `GET` | `/api/v1/chat/{session_id}/history` | Your messages in a session |
| `POST` | `/api/v1/ingest` | Multipart upload with `access_level` and `department_id`. Returns a job; ingestion runs on the worker |
| `GET` | `/api/v1/ingest/{job_id}` | Job status, document id and chunk counts |
| `POST` | `/api/v1/feedback` | Rate an answer `1` or `-1`, with an optional comment |
| `GET` | `/api/v1/sources` | Which access policy, document source and structured source this instance runs |
| `POST` | `/api/v1/sources/sync` | Ingest everything the configured document source lists |
| `GET` | `/health`, `/health/ready` | Liveness, and readiness of PostgreSQL and Redis |

The event grammar, the fields of the final event and the error statuses are in
[docs/api.md](docs/api.md). The milliseconds spent in each stage go to the server log, with the
request id.

Nobody can ingest a document above their own clearance or into a department they are not in.

### MCP

`python -m app.mcp_server` serves document search to MCP clients over stdio. It offers one tool,
`search_documents`, and reads as the API key in `MCP_API_KEY`, so a client sees only what that key
may read. Every search is written to the audit log.

## Results

Retrieval on the 38 answerable single-turn cases of the golden set, from the `retrieval-eval` CI job
([run](https://github.com/Marwankhater/enterprise-rag-engine/actions/runs/45409205200)), with
`intfloat/multilingual-e5-small` embeddings. A hit means the section holding the reference passage
was retrieved.

| Retrieval | hit@1 | hit@5 | MRR@10 |
|---|---|---|---|
| Dense only (pgvector) | 0.684 | 0.974 | 0.811 |
| Sparse only (full text) | 0.632 | 0.974 | 0.789 |
| Hybrid (RRF) | 0.711 | 0.974 | 0.835 |
| Hybrid + `bge-reranker-base` | **0.737** | **1.000** | **0.850** |

Access-control leaks (a document the asker cannot read appearing in the top 30, over all 62
cases): **0**.

Hybrid search finds the right section first more often than either retriever alone, and the
reranker lifts it again and brings every reference passage into the top five.

End to end, on the fixed 24-case sample of the `quality-gate` job
([run](https://github.com/Marwankhater/enterprise-rag-engine/actions/runs/46378980464)), with
`openai/gpt-oss-120b` answering and `openai/gpt-oss-20b` grading and verifying, both on Groq:

| Metric | Value |
|---|---|
| Ragas faithfulness | **0.964** |
| Ragas context recall | **0.878** |
| Ragas answer relevancy | 0.911 |
| Refusal accuracy (unanswerable and access-restricted cases) | **1.000** |
| Answer rate on answerable cases | 0.833 |
| Citation rate on answered cases | 1.000 |
| Data questions with the right figure (SQL only, and SQL plus a document) | **4 of 5** |
| Access-control leaks | **0** |
| Latency p50 / p95, before the latency work below | 10.7 s / 29.1 s |

Every single-hop, multi-hop, SQL, follow-up, unanswerable and access-restricted case behaved
correctly. Three answerable questions were refused: one exact-term lookup (the draft cited no
source), one Arabic question and one mixed question, where the verifier found no source for who
approved a discount. Refusing is the designed failure mode: when the verifier cannot check an
answer against its sources, the agent says so instead of guessing.

Mixed questions are split by the router: the SQL tool gets only the data part and the search gets
only the document part. Before that change the same sample answered 0 of 2 mixed questions
([run](https://github.com/Marwankhater/enterprise-rag-engine/actions/runs/46200395659)), after it 2 of 2
([run](https://github.com/Marwankhater/enterprise-rag-engine/actions/runs/46202697284)) and 1 of 2 on
the run above. Scores move between runs because the models answer differently each time:
faithfulness was 0.964, 0.933, 0.944 and 0.964 on the last four valid runs, and context recall
0.929, 0.867, 0.878 and 0.878. Latency includes waiting on free-tier rate limits.

## What a short result list gives away

Permission filters are tested by looking for restricted text in the results. We tested something else:
can a caller find out *that* restricted documents on a topic exist, without seeing any of them?

![Results returned per topic, with the topic restricted and with the topic absent](docs/existence-leak.png)

With pgvector's iterative scan off, the default before version 1.0.0, yes. Over 30 topics and 1,200
searches:

| | Iterative scan off | Iterative scan on (this engine) |
|---|---|---|
| Searches that came back short, topic restricted | **199 of 600** | 0 of 600 |
| Searches that came back short, topic absent | 5 of 600 | 0 of 600 |
| Telling the two apart from 10 questions (AUC, 0.5 is a coin toss) | **0.78** | 0.50 |

One rule predicts it: a list is short when more than `ef_search - k` of the `ef_search` nearest chunks
are ones the caller cannot read. Applied to the embeddings alone, without running the search, it called
1,185 of the 1,200 searches correctly. The method, the limits, a strict `RETRIEVAL_SCAN=exact` mode and related work are in
[docs/existence-leak.md](docs/existence-leak.md).

## Latency

10.7 s at p50 was the reason this was not deployable. Measuring the stages rather than guessing:
the agent now records a `timings` object for every answer, and `benchmarks/latency.py` repeats the
measurement over the golden set. On one CPU core with `BAAI/bge-reranker-base`, the real pgvector
database and the real embeddings:

| Stage | Measured |
|---|---|
| Cross-encoder, 30 candidates of about 300 tokens | **8.34 s** |
| Cross-encoder, 12 candidates | **3.35 s** |
| Cross-encoder, 8 candidates | **2.09 s** |
| Hybrid search, one query, both retrievers in one statement | 30 to 55 ms |
| Query embedding, `multilingual-e5-small` | 110 ms |
| Loading the four parent sections | 1 to 14 ms |

The reranker was the request. Two other costs were structural: five model round trips per answer
(route, grade, generate, verify, and a rewrite on retry), and an answer that was held back until
verification finished.

Four changes, each its own commit:

1. **Rerank a shorter list.** The fused candidates are cut to `RERANK_CANDIDATES` (12) before the
   cross-encoder. That is 60 percent of the reranking time, and it is the largest single win.
2. **Skip the grader when the reranker has already answered its question.** The grader asks whether
   the retrieved passages answer the question; a cross-encoder score at or above `GRADE_SKIP_SCORE`
   (0.9) is that same judgement, made locally. One fewer round trip.
3. **Verify against the cited passages only.** The verifier read all four loaded sections plus the
   SQL result; it now reads the one or two the answer cites, with the numbering the answer uses.
   Shorter prompt, less to prefill, and a stricter check: a claim drawn from an uncited section is
   now unsupported.
4. **Stream, and do the rest in parallel.** Generation streams through the graph, so the first token
   no longer waits for verification. The question is embedded once instead of twice, a rewrite's
   queries are one batch, and the document searches and the SQL query run concurrently.

What this costs in accuracy, stated rather than hidden:

- Cutting candidates at 12 can only lose a case whose answering passage ranked below 12 in the fused
  list. Hybrid hit@5 is 0.974 and hit@1 0.711, so the answering passage is nearly always inside the
  first twelve; the retrieval evaluation in CI is what confirms the exact effect on hit@1 and MRR.
- Skipping the grader can only matter when the top passage is confidently relevant but the answer
  needs more than it, which is the multi-hop case. Those are the cases where a rewrite would have
  been triggered. `GRADE_SKIP_SCORE=0` grades every request again.
- Verification against cited passages only can only refuse more, never less. In the run above, three
  answerable questions were refused and the gate allows an answer rate of 0.60.

The end-to-end numbers for the changed pipeline have to come from the `quality-gate` job, which needs
a model provider key: this work could not run it. The retrieval numbers can be reproduced anywhere:

```bash
python -m benchmarks.latency retrieval --rerank-candidates 30,12
python -m benchmarks.latency chat --cases 24      # provider time is modelled, everything else is real
```

## Evaluation

`tests/golden_dataset.json` holds 62 questions over the sample corpus and sales data: single-hop,
multi-hop across documents, exact technical tokens, unanswerable, access-restricted, SQL only,
SQL plus a document, Arabic, and follow-ups that need the previous turn. Every reference passage
and every SQL value is checked by the test suite against the documents and the seeded database.

```bash
python -m ml_pipeline.evaluate_rag retrieval            # hit@1, hit@5, MRR@10 per retrieval mode
python -m ml_pipeline.evaluate_rag end-to-end --gate    # Ragas plus refusal, SQL and leak checks
```

The retrieval stage compares dense only, sparse only, hybrid, and hybrid with the reranker, and
counts access-control leaks. The end-to-end stage runs the agent on every case and reports Ragas
faithfulness, context recall and answer relevancy, refusal accuracy, SQL accuracy, citation rate,
latency and tokens. With `--gate` it fails when faithfulness is below 0.85, context recall below
0.80, refusal accuracy below 0.85, or any citation comes from a document the asker cannot read.

In CI, `test` and `retrieval-eval` run on every push. `quality-gate` runs when the repository has
an `LLM_API_KEY` secret; by default it scores a fixed, category-balanced sample of 24 cases to stay
within free-tier rate limits, and a manual run can score all 62.

## Fine-tuning the reranker

```bash
python -m ml_pipeline.train_reranker build-data --questions-per-chunk 3
python -m ml_pipeline.train_reranker train --epochs 2
RERANKER_MODEL=ml_pipeline/output/reranker-ft  # serve it
```

`build-data` asks the model for questions each chunk answers, then mines hard negatives: chunks
hybrid search ranks highly for that question that come from a different section. Rated answers
from the feedback table are added, with the passages behind a thumbs-up as positives and those
behind a thumbs-down as negatives. Golden-set questions are excluded. `train` holds out whole
documents, scores the base model on them, fine-tunes, scores again and saves both results next
to the model. The `train-reranker` workflow does all of this on a GitHub runner and uploads the
model.

First run ([run](https://github.com/Marwankhater/enterprise-rag-engine/actions/runs/46204883094)):
138 synthetic training questions, 690 pairs, 2 epochs on CPU, no feedback yet.

| Reranker | Golden set hit@1 | hit@5 | MRR@10 | Held-out synthetic MAP |
|---|---|---|---|---|
| `BAAI/bge-reranker-base` | 0.737 | **1.000** | 0.850 | **0.897** |
| Fine-tuned | **0.789** | 0.974 | **0.872** | 0.884 |

The fine-tuned model puts the right passage first more often, but drops one golden case out of the
top five and scores slightly lower on the held-out documents. With 38 golden cases that is not a
clear win, so the base model stays the default. Real feedback, which the synthetic questions only
stand in for, is what should move it.

## Development

```bash
pip install -e ".[dev]"             # add ".[models]" for local embeddings and the reranker
docker compose up -d postgres redis
pytest                              # 176 tests; the database tests skip if PostgreSQL is not reachable
ruff check . && ruff format --check .
```

Tests use a real PostgreSQL with pgvector and a real Redis, an offline hashing embedder and a
scripted chat model, so they need no network and no keys.

```text
app/
  api/v1/endpoints/   chat (SSE, cache, history), ingest (upload, job status), feedback
  core/               settings, auth and rate limits, logging and tracing
  db/                 async engine and pool, SQLAlchemy models
  ingestion/          parser, chunker, pipeline, Celery tasks
  retrieval/          embeddings, hybrid search, reranker, SQL tool
  agents/             state, nodes, graph, model client
  cache/              semantic cache
migrations/           Alembic: core schema; sales schema and the read-only role
ml_pipeline/          evaluate_rag.py, train_reranker.py
scripts/              seed_sales.py, ingest_examples.py
examples/             sample corpus (fictional company) and its access manifest
tests/                unit and integration tests, golden_dataset.json
```

## Limitations

- Scanned PDFs are rejected with a clear error; there is no OCR step.
- The sample corpus is small (nine documents), so retrieval scores on it are higher than they
  would be on a large real corpus. The pipeline, not the absolute numbers, is the point.
- The reranker fine-tuning data is mostly synthetic until real feedback accumulates.
- RediSearch only indexes database 0, so the semantic cache needs `REDIS_URL` on database 0 to use
  vector search; on plain Redis it falls back to an in-process scan, which suits development only.

## Credits

This project started from [rag-starter-fastapi](https://github.com/dhairyasenjaliya/rag-starter-fastapi)
by Dhairya Senjaliya (MIT), which provided the original FastAPI and pgvector starting point and three
of the sample documents. It has since been rebuilt into the system described here. MIT licensed; see
[LICENSE](LICENSE).
