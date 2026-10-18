# DocIntel: Hybrid RAG with citation verification and an evaluation harness

DocIntel answers questions about internal engineering and compliance documents, and it
**shows its evidence**. Every answer is broken into claims, each claim cites the chunk it
came from, and a deterministic verifier checks those citations before anything is shown.
If the documents don't contain the answer, it refuses.

```
 data/raw/*.md|*.pdf
        │  loader + structure-aware chunker (heading breadcrumbs, SHA-256 chunk IDs)
        ▼
 data/processed/chunks.json ───────────────┬──────────────────────────────┐
        │                                  │                              │
        ▼                                  ▼                              │
 Dense: MiniLM / Gemini embeddings   Sparse: BM25 Okapi                   │
   in ChromaDB or Postgres+pgvector    (identifier-aware tokenizer)       │
   (HNSW, cosine)                                                         │
        └────────────── Reciprocal Rank Fusion (k = 60) ──────────────────┤
                               │  optional cross-encoder re-rank           │
                               ▼                                           │
            Grounded generation (Gemini | Claude | offline baseline)      │
            Pydantic schema: claims + chunk IDs + explicit refusal         │
                               ▼                                           │
            Citation verifier: provenance, numbers, keyword overlap        │
                               ▼                                           ▼
            FastAPI  /v1/query  ·  Streamlit UI  ·  Eval harness (40 questions, LLM-as-judge)
```

## What's in it

| Area | Implementation |
|---|---|
| Ingestion | Markdown + PDF loader; heading-aware, code-fence-aware chunker with parent-heading breadcrumbs; line-boundary windows with 15% overlap for long sections; deterministic content-hash IDs and dedup |
| Dense retrieval | Pluggable embedder (local all-MiniLM-L6-v2 ONNX, or Gemini `gemini-embedding-001`) and pluggable store (**ChromaDB** or **PostgreSQL + pgvector** with an HNSW index) |
| Sparse retrieval | BM25 Okapi with a tokenizer that keeps identifiers like `ERR-KMS-009` and `CB_FAIL_THRESHOLD` whole |
| Fusion and re-ranking | Reciprocal Rank Fusion; optional `cross-encoder/ms-marco-MiniLM-L-6-v2` re-rank (`hybrid_rerank` mode) |
| Generation | Provider-agnostic structured output: Gemini `response_schema`, or a forced Claude tool call; Pydantic validation; retries with exponential backoff and jitter; **fails closed** (refuses) on LLM errors |
| Verification | Hallucinated-citation check, numeric-consistency check, claim/evidence keyword overlap |
| Evaluation | 40-question golden set (15 single-hop, 15 multi-hop, 10 unanswerable), labelled by stable section numbers; Hit@k, Recall@k, MRR, answer accuracy, refusal and false-refusal rates, verifier pass rate, p50/p95 latency, optional LLM-as-judge; reports saved with full run metadata |
| Serving | FastAPI with a lifespan startup, typed request/response models, threadpool for blocking calls; Streamlit explorer |
| Engineering | 40 pytest tests (offline, plus a real pgvector test); Dockerfile + docker compose (db, api, ui); GitHub Actions CI with a recall quality gate |

## Quick start (Windows PowerShell; macOS/Linux are the same apart from venv activation)

```powershell
cd docintel
python -m venv .venv
.venv\Scripts\Activate.ps1
pip install -r requirements.txt
copy .env.example .env            # then edit .env (see "LLM providers")

python -m app.ingestion.chunker   # build data/processed/chunks.json
pytest                            # 40 tests, all offline
python -m app.evaluation.run_eval # benchmark -> reports/benchmark_latest.md
uvicorn app.api.main:app --port 8000      # http://localhost:8000/docs
streamlit run ui/streamlit_app.py         # http://localhost:8501
```

Whole stack with Postgres + pgvector:

```powershell
docker compose up --build         # db :5432, api :8000, ui :8501
```

Optional re-ranker: `pip install -r requirements-rerank.txt`, then use `mode=hybrid_rerank`.

## LLM providers

| `LLM_PROVIDER` | Cost | What you need |
|---|---|---|
| `offline` (default) | free | nothing. A transparent extractive baseline, not an LLM |
| `gemini` | free tier | `GEMINI_API_KEY` from Google AI Studio |
| `anthropic` | paid (prepaid credits) | `ANTHROPIC_API_KEY` |

Real answer-quality numbers need an LLM: `python -m app.evaluation.run_eval --judge`.

## Benchmark

`python -m app.evaluation.run_eval` writes `reports/benchmark_latest.md`, with the
embedding model, vector store, generator, prompt version and git commit at the top.
Only quote numbers from a report whose header shows the setup you're describing.
(The `hashing` embedder is a test-only stand-in, and the report warns when it was used.)

Results: see [`reports/benchmark_latest.md`](reports/benchmark_latest.md).

## Honest limitations

- The corpus is small and synthetic (5 documents, 30 chunks), written to contain the kind
  of exact identifiers that break pure vector search. Numbers are a regression signal,
  not proof of performance at scale.
- The verifier is lexical. It catches invented chunk IDs and wrong numbers, but not every
  paraphrase or twisted meaning. The LLM-as-judge is the semantic check, and a judge from
  the same model family as the generator can be biased toward it.
- The golden set was written by the same person who wrote the documents.

## Project layout

```
app/config.py              all settings (pydantic-settings, .env)
app/ingestion/             loader.py (md, pdf), chunker.py
app/retrieval/             embeddings.py, vector_store.py (chroma, pgvector), dense.py,
                           sparse.py, fusion.py, reranker.py, hybrid.py
app/generation/            prompts.py (schemas + prompts), llm.py (providers),
                           generator.py, verifier.py
app/evaluation/            golden_set.json, metrics.py, run_eval.py
app/api/main.py            FastAPI
ui/streamlit_app.py        Streamlit
tests/                     pytest suite
db/init.sql, Dockerfile, docker-compose.yml, .github/workflows/ci.yml
docs/LEARNING_GUIDE.md     learn the project from the basics
docs/INTERVIEW_PREP.md     pitch, likely questions and model answers
```
