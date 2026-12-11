# Retrieval latency, BAAI/bge-reranker-base

6 answerable cases, no model calls, cache disabled.

| Stage | p50 ms | p95 ms | n |
|---|---|---|---|
| embed | 108.5 | 186.4 | 6 |
| parents@12 | 14.2 | 19.2 | 6 |
| rerank@12 | 7608.9 | 9032.0 | 6 |
| search | 30.1 | 43.0 | 6 |
| total@12 | 7800.9 | 9226.6 | 6 |
