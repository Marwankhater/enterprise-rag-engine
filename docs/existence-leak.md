# Short lists: when a permission filter tells you what it hides

A permission filter in the `WHERE` clause keeps restricted text out of the results. With an HNSW
index it can still give away that restricted documents on a topic exist, because the index finds the
nearest chunks first and PostgreSQL drops the unreadable ones afterwards. If too many are dropped, the
caller gets fewer results than they asked for.

![Results returned per topic, with the topic restricted and with the topic absent](existence-leak.png)

- With pgvector's iterative scan **off**, 199 of 600 searches about a restricted topic came back
  short. For the same topics absent from the corpus it was 5 of 600. pgvector had it off by default
  from 0.8.0 until 1.0.0 (December 2026), and earlier versions do not have it.
- With iterative scan **on**, which is how this engine has always run, every search returned all 30
  results, and neither the number of results nor the latency told the two cases apart. It is
  documented as a recall feature. Here it also closes the leak.
- When a list comes back short can be predicted with one subtraction, below.

## A rule for when it leaks

An HNSW scan without iteration hands over the `ef_search` nearest chunks, whoever may read them. The
caller asked for `k`. So the list should come back short when

> more than `ef_search - k` of the `ef_search` nearest chunks are ones the caller cannot read.

With `ef_search = 100` and `k = 30` that is more than 70. To test it as a prediction, we counted the
restricted chunks among the 100 nearest to each question from the embeddings alone, without the
database. The rule named 199 of the 1,200 searches as short. 194 of them were, and it missed 10 others:
1,185 correct calls. The misses are expected, because HNSW is approximate and does not hand over
exactly the 100 nearest.

What follows from it:

- Small restricted topics leak less than large ones. Below 60 chunks, 21 of 300 searches came back
  short, against 4 of 300 with the topic absent. The largest topic, with 471 restricted chunks,
  returned 6 of 30 on average.
- pgvector's default `ef_search` is 40. A search for 30 results is then short as soon as 11 of the 40
  nearest chunks are restricted. This is the rule applied, not a separate measurement.
- Raising `ef_search` moves the threshold and does not remove it.
- Iterative scan removes it until `hnsw.max_scan_tuples` (20,000 by default) runs out. A caller next
  to more restricted chunks than that should see short lists again. Also not measured.

## Who is asking

A caller with a valid key and the lowest clearance, who wants to know whether the company holds
documents on some topic, for example an acquisition or an investigation. They can ask any question and
see how many results come back and how long it took. They never see a restricted word, so a leak metric
that counts restricted chunks in the results reports zero.

This applies to an API that returns the vector search results themselves. In this engine the list is
first fused with keyword search and reranked. The chat endpoint then returns an answer with citations,
and the MCP tool `search_documents` returns at most ten passages, without scores or timings. What
reaches their callers was not measured separately.

## How it was measured

`benchmarks/existence_leak.py` runs the engine's own search on PostgreSQL 16 with pgvector 1.0.0 and
reads the work from `auto_explain`.

The corpus is the docstrings of the Python standard library, embedded with the engine's default model.
Each module is a topic, and the 30 modules with at least 40 docstrings are the candidates. In each run
a random half of them is ingested as restricted and the other half is left out. Then the halves are
swapped, so every topic is measured both ways. Four runs in all. The caller asks ten held-out
questions per topic and ranks the topics by one signal. An AUC of 0.5 is a coin toss and 1.0 is
certainty. Intervals are 95%, from resampling the topics.

| What is observed | Who can see it | Iterative scan off | Iterative scan on | Exact |
|---|---|---|---|---|
| Missing results, 1 question | caller | **0.68** (0.59 to 0.76) | 0.50 | 0.50 |
| Missing results, 10 questions | caller | **0.78** (0.70 to 0.86) | 0.50 | 0.50 |
| Latency, 10 questions | caller | 0.53 (0.48 to 0.57) | 0.51 (0.45 to 0.56) | 0.59 (0.52 to 0.65) |
| Rows dropped by the filter, 1 question | database only | 0.91 (0.86 to 0.96) | 0.91 (0.86 to 0.96) | 0.50 |
| recall@30 against exact search | | 0.92 | 0.99 | 1.00 |
| Search latency, p50 | | 49 ms | 48 ms | 249 ms |

Pages read are in the report too. They do not separate the cases with iterative scan on: restricted
chunks made small topics slightly cheaper to search and large ones more expensive.

The dropped-rows line is a warning for operators: `EXPLAIN` output and slow-query plans show which
questions sit next to restricted documents, even when the caller sees nothing. Treat them as
confidential.

### The keyword side

The `tsvector` index has the same shape: it returns every row with the word and PostgreSQL then checks
the permission. The test is 4,000 readable chunks plus *n* restricted ones containing a code word that
appears nowhere else. The search returns nothing in every case. The table shows the pages read beyond a
search for a word that is not in the corpus at all.

| Restricted chunks with the word | 0 | 1 | 2 | 5 | 20 | 100 |
|---|---|---|---|---|---|---|
| Index | 0 | **1** | 1 | 2 | 3 | 10 |
| Exact | 0 | 0 | 0 | 0 | 0 | 0 |

One restricted chunk is visible as one extra page, in seven readings out of seven. As with dropped
rows, only the database side sees that count.

## What the engine does about it

- `hnsw.iterative_scan` stays on, and a test fails if it is ever turned off.
- `RETRIEVAL_SCAN=exact` is there for deployments where even the work must not depend on restricted
  chunks near the question. Readable chunks are selected first, in a `MATERIALIZED` subquery, and only
  those are compared. A test checks the query plan. It costs about five times the search latency above
  and grows with what the caller can read: 1.7 s against 0.26 s at 20,000 readable chunks. Beyond that,
  partition the index by permission instead (HoneyBee and VEDA, below).
- Stage timings are in the server log and no longer in the API. This is a precaution. When iteration
  had to scan further, the search took 2 ms longer at the median (0.4 to 5.1), too little to tell topics
  apart here but free to give up.

## Limits

- One corpus, in English, with one embedding model.
- The caller knows the candidate topics and has others to compare with.
- Latency was measured once per question, next to the database, on a machine busy with other work. "No
  signal" there is weak evidence. The exact column shows the noise: its work is identical in both cases
  and its interval still misses 0.5.
- Exact mode reads the whole table, so the total number of restricted chunks can show in every query.
  What it hides is the topic.
- PostgreSQL only uses HNSW when the table is large enough. It read the whole table at 3,279 and 4,830
  chunks and used the index at 5,403. The corpus therefore includes 5,000 random readable chunks, far
  from every question. In a check on five questions, going from 2,000 to 12,000 of them changed the dropped rows by at
  most two.
- On the docstring questions PostgreSQL did not use the keyword index, so the keyword result rests on
  the code-word test alone.

## Related work

We found no earlier measurement of short lists as a way to detect restricted documents in vector
search. The closest work:

- pgvector's [README](https://github.com/pgvector/pgvector#filtering) explains that filtering happens
  after the index scan and can return too few rows, as a recall problem.
- Espiritu and Cash, [Plaintext Recovery Against Post-Filtering Access Control](https://arxiv.org/abs/2608.11730)
  (USENIX Security 2026): timing recovers hidden values from PostgreSQL row level security on B-tree
  indexes, and from Elasticsearch scoring. Vector indexes are not covered.
- OWASP GenAI, [Vector and Embedding Weaknesses](https://github.com/GenAI-Security-Project/GenAI-LLM-Top10/blob/main/2026/final/LLM09_VectorAndEmbeddingWeaknesses.md)
  (2026): warns that result counts, scores and timing can give away a document's existence, without
  measurements.
- Thornton, [arXiv 2602.08668](https://arxiv.org/abs/2602.08668): finds vector-only RAG with
  prefiltering robust against cross-tenant leakage, counting leaked content.
- [HoneyBee](https://arxiv.org/abs/2505.01538) and [VEDA](https://arxiv.org/abs/2605.01342): vector
  indexes partitioned by role.

## Run it

Use an empty database: this deletes every document in `DATABASE_URL`.

```bash
python -m benchmarks.existence_leak leak --wipe-database     # about half an hour on a laptop
python -m benchmarks.existence_leak canary --wipe-database
python -m benchmarks.existence_leak scale --wipe-database
```

Results are written to `reports/existence-*.json`.
