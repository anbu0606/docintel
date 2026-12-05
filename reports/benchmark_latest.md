# DocIntel benchmark

- Run: 2026-12-05T05:05:49+00:00 (commit `aedcc3b`)
- Questions: 40 (single_hop=15, multi_hop=15, unanswerable=10) over 30 chunks from 5 documents
- Embeddings: all-MiniLM-L6-v2 (local ONNX) | Vector store: pgvector | top_k = 3
- Generator: gemini:gemini-3.5-flash-lite | Prompt: grounded-v2 | Judge: none
- Answer metrics measured for: hybrid, hybrid_rerank (other modes: retrieval only)

## Overall

| Metric | hybrid | hybrid_rerank |
|---|---|---|
| Hit@k (answerable) | 96.7% | 100.0% |
| Recall@k (answerable) | 96.7% | 100.0% |
| MRR | 0.933 | 1.0 |
| Answer accuracy (keywords) | 96.7% | 100.0% |
| Refusal accuracy (unanswerable) | 90.0% | 90.0% |
| False refusal rate (answerable) | 3.3% | 0.0% |
| Citation verifier pass rate | 100.0% | 100.0% |
| Generation errors | 0 | 0 |

## Latency

| Metric | hybrid | hybrid_rerank |
|---|---|---|
| Retrieval p50 | 287.1 ms | 957.1 ms |
| Retrieval p95 | 354.9 ms | 1505.2 ms |
| End-to-end p50 | 292.0 ms | 3998.7 ms |
| End-to-end p95 | 355.5 ms | 9495.5 ms |

## Exact identifiers (codes like ERR-KMS-009), 7 questions

| Metric | hybrid | hybrid_rerank |
|---|---|---|
| Recall@k | 85.7% | 100.0% |
| MRR | 0.786 | 1.0 |

## Natural-language paraphrases, 8 questions

| Metric | hybrid | hybrid_rerank |
|---|---|---|
| Recall@k | 100.0% | 100.0% |
| MRR | 1.0 | 1.0 |

## Multi-hop (needs 2 sections), 15 questions

| Metric | hybrid | hybrid_rerank |
|---|---|---|
| Recall@k | 100.0% | 100.0% |
| MRR | 0.967 | 1.0 |
