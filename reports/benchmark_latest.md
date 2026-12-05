# DocIntel benchmark

- Run: 2026-12-05T04:09:28+00:00 (commit `2660e14`)
- Questions: 40 (single_hop=15, multi_hop=15, unanswerable=10) over 30 chunks from 5 documents
- Embeddings: all-MiniLM-L6-v2 (local ONNX) | Vector store: pgvector | top_k = 3
- Generator: gemini:gemini-3.5-flash-lite | Prompt: grounded-v2 | Judge: none
- Answer metrics measured for: dense_only, sparse_only, hybrid (other modes: retrieval only)

## Overall

| Metric | dense_only | sparse_only | hybrid |
|---|---|---|---|
| Hit@k (answerable) | 93.3% | 100.0% | 96.7% |
| Recall@k (answerable) | 91.7% | 100.0% | 96.7% |
| MRR | 0.883 | 1.0 | 0.933 |
| Answer accuracy (keywords) | 90.0% | 100.0% | 96.7% |
| Refusal accuracy (unanswerable) | 100.0% | 90.0% | 90.0% |
| False refusal rate (answerable) | 10.0% | 0.0% | 3.3% |
| Citation verifier pass rate | 100.0% | 100.0% | 100.0% |
| Generation errors | 0 | 0 | 0 |

## Latency

| Metric | dense_only | sparse_only | hybrid |
|---|---|---|---|
| Retrieval p50 | 287.4 ms | 0.3 ms | 272.0 ms |
| Retrieval p95 | 333.0 ms | 0.6 ms | 325.9 ms |
| End-to-end p50 | 300.5 ms | 12.6 ms | 279.8 ms |
| End-to-end p95 | 341.5 ms | 16.9 ms | 326.7 ms |

## Exact identifiers (codes like ERR-KMS-009), 7 questions

| Metric | dense_only | sparse_only | hybrid |
|---|---|---|---|
| Recall@k | 71.4% | 100.0% | 85.7% |
| MRR | 0.643 | 1.0 | 0.786 |

## Natural-language paraphrases, 8 questions

| Metric | dense_only | sparse_only | hybrid |
|---|---|---|---|
| Recall@k | 100.0% | 100.0% | 100.0% |
| MRR | 0.938 | 1.0 | 1.0 |

## Multi-hop (needs 2 sections), 15 questions

| Metric | dense_only | sparse_only | hybrid |
|---|---|---|---|
| Recall@k | 96.7% | 100.0% | 100.0% |
| MRR | 0.967 | 1.0 | 0.967 |
