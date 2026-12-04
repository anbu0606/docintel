# DocIntel benchmark

- Run: 2026-12-04T13:45:02+00:00 (commit `36cdc13`)
- Questions: 40 (single_hop=15, multi_hop=15, unanswerable=10) over 30 chunks from 5 documents
- Embeddings: all-MiniLM-L6-v2 (local ONNX) | Vector store: chromadb | top_k = 3
- Generator: offline-extractive | Prompt: grounded-v2 | Judge: none

> Note: answers come from the offline extractive baseline (no LLM). Answer/refusal numbers describe that baseline, not an LLM.

## Overall

| Metric | dense_only | sparse_only | hybrid |
|---|---|---|---|
| Hit@k (answerable) | 93.3% | 100.0% | 96.7% |
| Recall@k (answerable) | 91.7% | 100.0% | 96.7% |
| MRR | 0.883 | 1.0 | 0.933 |
| Answer accuracy (keywords) | 23.3% | 30.0% | 26.7% |
| Refusal accuracy (unanswerable) | 40.0% | 40.0% | 40.0% |
| False refusal rate (answerable) | 46.7% | 40.0% | 40.0% |
| Citation verifier pass rate | 100.0% | 100.0% | 100.0% |
| Generation errors | 0 | 0 | 0 |

## Latency

| Metric | dense_only | sparse_only | hybrid |
|---|---|---|---|
| Retrieval p50 | 343.7 ms | 0.1 ms | 267.9 ms |
| Retrieval p95 | 897.0 ms | 0.3 ms | 318.9 ms |
| End-to-end p50 | 344.1 ms | 0.6 ms | 268.3 ms |
| End-to-end p95 | 898.3 ms | 0.9 ms | 319.8 ms |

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
