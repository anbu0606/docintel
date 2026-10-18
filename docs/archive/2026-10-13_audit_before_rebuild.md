# DocIntel: Project History and Learning Guide

Written 13 Oct 2026 after reading every file in `docintel/`: code, data, docs, the saved benchmark and the vector database.
Use it to understand the project from top to bottom, explain it honestly in interviews, and plan what to build next.

---

## 1. What DocIntel is, in plain English

DocIntel is a **question-answering system over company documents**. You ask something like *"What does error code ERR-KMS-009 mean?"* and it:

1. **Finds** the most relevant paragraphs in the documents (retrieval).
2. **Asks an LLM** (Gemini) to answer using *only* those paragraphs, citing each paragraph's ID (grounded generation).
3. **Checks the citations** automatically, so an answer that cites something it never saw gets flagged (verification).

This pattern is called **RAG (Retrieval-Augmented Generation)**. What makes DocIntel more than a basic RAG demo is that it uses **two search methods together** (hybrid search), and it **verifies citations** instead of trusting the model.

---

## 2. Timeline: what was built and when

| Date | What happened | Evidence |
|---|---|---|
| ~6 Sep 2026 | Planned in `AI_ENGINEERING_FDE_PROJECT_GUIDE.md`, which chose "Hybrid RAG + Eval Harness" over GraphRAG and multi-agent options | Root folder guide |
| 6 Sep 2026 | All code written: chunker, dense/sparse/hybrid retrieval, RRF, generator, verifier, eval harness, FastAPI, Streamlit UI. Benchmark run, `benchmark_report.json` saved | File dates in `app/`, `data/` |
| 9 Sep 2026 | Five study guides added in `docs/` (01 to 05), one per stage, with interview talking points | `docs/` dates |

The code was generated with Antigravity (Gemini). That's fine, but it means **you need to learn it to the level where you could rebuild it**. Sections 4 and 9 are designed for that.

---

## 3. Folder map

```
docintel/
├── .env.example            GEMINI_API_KEY, model names, Chroma folder
├── requirements.txt        google-genai, chromadb, rank-bm25, fastapi, streamlit, pydantic...
├── README.md               headline numbers + architecture diagram
├── data/
│   ├── raw/                3 synthetic Markdown docs (the "company documents")
│   │   ├── cloud_security_standard.md   (IAM, KMS errors like ERR-KMS-009, data retention)
│   │   ├── developer_api_guide.md       (API keys, rate limits, idempotency keys)
│   │   └── platform_sla_operations.md   (SLAs, P1 response times, circuit breakers)
│   ├── processed/
│   │   ├── chunks.json               18 chunks produced by the chunker
│   │   └── benchmark_report.json     saved results of the eval run
│   └── chroma_db/            the vector database (384-dimension embeddings)
├── app/
│   ├── ingestion/chunker.py       Stage 1: split docs into chunks
│   ├── retrieval/dense.py         Stage 2a: vector search (ChromaDB)
│   ├── retrieval/sparse.py        Stage 2b: keyword search (BM25)
│   ├── retrieval/fusion.py        Stage 2c: combine both (RRF)
│   ├── retrieval/hybrid.py        wrapper: dense_only / sparse_only / hybrid modes
│   ├── generation/prompts.py      Pydantic answer schema + system prompt
│   ├── generation/generator.py    calls Gemini (or an offline fallback)
│   ├── generation/verifier.py     audits citations
│   ├── evaluation/golden_set.json 10 test questions
│   ├── evaluation/run_eval.py     runs dense vs hybrid, prints and saves metrics
│   └── api/main.py                FastAPI: POST /v1/query, GET /v1/health
├── ui/app.py (= ui/streamlit_app.py, identical copies)   Streamlit explorer + benchmark tab
└── docs/01 to 05 *.md             study guides written by Antigravity
```

**Note:** there is **no `tests/` folder**. `pytest` is in requirements, but DocIntel has no automated tests. GovAgent has 54.

---

## 4. How a question flows through the system (step by step)

### Stage 1: Chunking (`app/ingestion/chunker.py`)
- Splits each Markdown file at headings (`#`, `##`, `###`) using a regex. Each section becomes one chunk, so a list or procedure isn't cut in half.
- Keeps a **breadcrumb title**, e.g. `Enterprise Cloud Security Standard > 2.1 Least Privilege`. That context travels with the chunk.
- If a section is longer than 1,000 characters, it's split into overlapping windows (15% overlap) labelled "Part 1", "Part 2" and so on.
- Each chunk gets a **deterministic ID**: the first 12 hex characters of `SHA-256(doc_id | section_title | first 64 chars)`. The same text always gets the same ID, so re-ingesting doesn't create duplicates and citations stay stable.
- Output: `data/processed/chunks.json` (**18 chunks** from the 3 docs).

### Stage 2a: Dense search (`dense.py`)
- Stores chunks in **ChromaDB** with cosine distance (HNSW index).
- Embeddings: if `GEMINI_API_KEY` is set, it uses Gemini `text-embedding-004`. Otherwise it uses Chroma's built-in local **all-MiniLM-L6-v2** model (free, runs on CPU).
- **Your saved index uses 384-dimension vectors, which is MiniLM.** So the benchmark ran *without* a Gemini key (this matters in section 6).
- Good at *meaning* ("how long can a developer stay logged in?" matches "session duration 60 minutes").

### Stage 2b: Sparse search (`sparse.py`)
- **BM25Okapi** (the `rank-bm25` library): classic keyword scoring based on term frequency and how rare a word is.
- A custom tokenizer keeps characters like `-`, `_`, `.`, `:` so `ERR-KMS-009` and `CB_FAIL_THRESHOLD` stay as one token.
- Good at *exact codes*, which embeddings often miss.

### Stage 2c: Fusion (`fusion.py`)
- **Reciprocal Rank Fusion**: `score(chunk) = Σ 1 / (60 + rank)` across both result lists.
- It uses only *rank positions*, never raw scores. Cosine (0 to 1) and BM25 (unbounded) aren't comparable, and RRF avoids normalising them.
- Hybrid mode takes the top 10 from each engine and fuses them into the top k (3 in the eval).

### Stage 3: Grounded generation (`prompts.py`, `generator.py`)
- `GroundedAnswer` (Pydantic) is the required output shape: `has_sufficient_context`, `direct_answer`, a list of `claims` (each with `supporting_chunk_ids`), `confidence_level` (HIGH, MEDIUM, LOW or REFUSAL) and `refusal_reason`.
- Gemini 2.0 Flash is called with `response_schema=GroundedAnswer` and `temperature=0.1`. The system prompt says: use only the context, cite every claim, refuse if the answer isn't there.
- **Offline fallback:** with no API key (or if Gemini errors), `_local_fallback_synthesizer` copies the first line of the top chunk as the answer, cites that chunk, and always returns `HIGH` confidence. **It never refuses.**

### Stage 4: Verification (`verifier.py`)
For each claim:
1. Is every cited chunk ID in the retrieved set? If not, it's a **hallucinated citation**.
2. Do at least 35% of the claim's content words (more than 3 letters, minus stopwords) appear in the cited chunk? If not, it's an **unsupported claim**.

The result is PASS or FLAGGED, plus a citation accuracy % (verified claims divided by total claims). Refusals pass automatically.

### Stage 5: Evaluation (`run_eval.py`, `golden_set.json`)
- 10 questions: **8 answerable** (error codes, config values, an SLA, a retention policy) and **2 unanswerable** ("adversarial", e.g. EC2 Spot discounts in Sydney).
- For each mode (dense_only, then hybrid, at k = 3) it measures:
  - **Recall@3:** did the expected chunk ID appear in the top 3?
  - **Refusal accuracy:** did it refuse the 2 unanswerable questions?
  - **Citation accuracy** (from the verifier) and **average latency**.

### Serving
- **FastAPI** `POST /v1/query` takes `{query, top_k, mode}` and returns the answer, claims, retrieved sources, citation audit and latency. `GET /v1/health` reports the chunk count and supported modes.
- **Streamlit UI** has two tabs: a live query explorer (switch modes, pick example questions, see sources and the audit) and a benchmark tab.

---

## 5. Running it yourself

```bash
cd docintel
pip install -r requirements.txt
# optional: put GEMINI_API_KEY in your environment for real Gemini answers + embeddings
python app/ingestion/chunker.py          # builds data/processed/chunks.json
python app/retrieval/dense.py            # builds the Chroma index + a test query
python app/retrieval/sparse.py           # BM25 test queries
python app/retrieval/fusion.py           # RRF on mock lists (good for learning the maths)
python app/evaluation/run_eval.py        # benchmark: dense vs hybrid
streamlit run ui/app.py                  # UI
uvicorn app.api.main:app --port 8000     # API, then open http://localhost:8000/docs
```

**Warning:** if you switch between MiniLM and Gemini embeddings, delete `data/chroma_db/` first. A collection built with 384-dimension vectors can't take 768-dimension ones.

---

## 6. What the numbers really mean (read this before any interview)

Saved results (`data/processed/benchmark_report.json`):

| Metric | Dense-only | Hybrid |
|---|---|---|
| Recall@3 | 37.5% | 50.0% |
| Citation accuracy | 100% | 100% |
| Refusal accuracy | 0% | 0% |
| Avg latency | 311 ms | 481 ms |

**Honest reading:**
1. **Recall is real but small.** 37.5% vs 50% is **3 of 8 vs 4 of 8** questions: hybrid search found one more correct chunk. The direction is right (BM25 helps exact codes), but 8 questions isn't statistically meaningful. Say *"on a small 8-question set"*.
2. **Citation accuracy (100%) is not meaningful in this run.** The index is 384-dimension (MiniLM), so no Gemini key was set, so the **offline fallback** produced every answer. The fallback copies text from the top chunk and cites that same chunk, so it passes verification by construction.
3. **Refusal accuracy is 0%** for the same reason: the fallback never refuses. With real Gemini it might refuse correctly, but that has **never been measured**.
4. **Latency** is retrieval plus local embedding, with no LLM call. Real Gemini calls would add roughly 0.5 to 2 seconds.

**So the only defensible claims today:**
- The architecture (hybrid retrieval, RRF, schema-enforced output, citation verifier, eval harness).
- The recall comparison, with its small sample size stated.

That's why the old resume lines ("94.2% verification accuracy", "sub-225ms P95", "pgvector", "zero hallucination") are retired.

---

## 7. How to talk about it in interviews (honest versions)

**"Walk me through DocIntel."**
> It's a RAG service over technical docs. I chunk by Markdown headings so procedures stay intact and give each chunk a deterministic SHA-256 ID. Retrieval runs two engines, ChromaDB for semantic similarity and BM25 for exact identifiers like error codes, and fuses them with Reciprocal Rank Fusion, because cosine and BM25 scores aren't on the same scale. Gemini answers through a Pydantic schema that forces claim-level chunk citations, and a verifier then checks every cited ID was actually retrieved and that the claim overlaps the chunk text.

**"Why hybrid instead of only vectors?"**
> Embeddings capture meaning but blur exact tokens. A query for `ERR-KMS-009` can rank a general encryption section above the exact error spec. BM25 rewards exact token matches. On my small golden set, hybrid retrieved the right chunk in 4 of 8 answerable questions against 3 of 8 for dense-only.

**"Why RRF and not a weighted average?"**
> BM25 scores are unbounded and shift as the corpus changes, so normalising them is fragile. RRF only uses rank positions: 1/(60 + rank), summed. It's simple and robust.

**"How do you stop hallucinations?"** (be precise)
> Three layers: the prompt restricts the model to the context, the schema forces explicit citations and a refusal field, and a deterministic verifier flags citations to chunks that weren't retrieved and claims with low lexical overlap. It reduces and *detects* hallucinations; it doesn't eliminate them. Keyword overlap is a weak check, and an NLI or LLM-judge check would be the next step.

**"What were your results?" / "What would you improve?"** (this honesty is a strength)
> The eval set is small, 10 questions, so I treat the numbers as a smoke test. I also found my saved run used the offline fallback rather than Gemini, so citation and refusal scores weren't meaningful. Next I'd grow the set to 30+ questions, rerun with Gemini, and report recall, refusal accuracy and P95 latency properly.

**Likely follow-ups to prepare:** What's HNSW? What's k = 60 in RRF? How does BM25 handle term frequency saturation (`k1`, `b`)? How would you chunk PDFs and tables? How would you evaluate answer quality (RAG triad: context relevance, groundedness, answer relevance)? How would you scale it (pgvector or a managed vector DB, re-ranking, caching)?

---

## 8. Known weaknesses (know these before an interviewer finds them)

| Weakness | Why it matters | Fix |
|---|---|---|
| No automated tests | Hard to claim "PyTest quality gates" | Add tests for chunker IDs, the RRF maths, verifier pass/fail cases and an API smoke test |
| 10-question eval, 2 unanswerable | Numbers aren't statistically meaningful | 30 to 50 questions across tiers |
| Benchmark ran on the offline fallback | Citation and refusal metrics are fake-perfect or zero | Rerun with `GEMINI_API_KEY`; save the report with the date and model name |
| Fallback never refuses | Unsafe default | Refuse when the top fused score is below a threshold |
| Keyword-overlap verifier | Paraphrases fail, copied-but-wrong claims pass | Add an NLI or LLM-as-judge check |
| Synthetic 3-doc corpus (18 chunks) | Small and easy | Add a real public corpus, e.g. Australian government policy docs or AWS docs |
| Duplicate UI files | Untidy | Delete `ui/streamlit_app.py` or `ui/app.py` |
| Uses `@app.on_event("startup")` | Deprecated in new FastAPI | Switch to a `lifespan` handler |

---

## 9. Learning roadmap (do these in order; each step unlocks a real resume claim)

1. **Run and read (1 to 2 days).** Run every `__main__` block in section 5 and print intermediate values. Hand-calculate RRF for one query.
2. **Real Gemini benchmark (half a day).** Set the key, delete `chroma_db`, rerun the eval. Record honest citation and refusal numbers. This **unlocks** "refusal accuracy X% / citation accuracy Y% with Gemini 2.0 Flash".
3. **Write tests (1 day).** Five to ten PyTest tests. This **unlocks** "PyTest test suite".
4. **Grow the eval (1 to 2 days).** Thirty or more questions, and P95 latency. This **unlocks** a credible recall delta and P95.
5. **pgvector backend (1 to 2 days).** Postgres in Docker with the `pgvector` extension, the same interface as `DenseRetriever`, benchmarked against Chroma. This **unlocks** "pgvector / PostgreSQL" honestly.
6. **Docker + GitHub Actions (1 day).** A Dockerfile, plus CI that runs the tests and the eval. This **unlocks** "Docker, CI/CD".
7. **Re-ranker (stretch).** A cross-encoder re-rank of the top 10, measured against plain RRF.

After each step, update `PROJECT_CATALOG_ANBU.md` section 4.1 (move the item to VERIFIED).

---

## 10. Glossary

- **RAG:** retrieve relevant text first, then let the LLM answer from it.
- **Chunk:** a piece of a document that gets indexed and retrieved.
- **Embedding:** a vector of numbers representing meaning. Similar meanings sit close together.
- **Cosine similarity:** the angle between two vectors (1 = same direction).
- **HNSW:** a graph index for fast approximate nearest-neighbour search (used by Chroma).
- **BM25:** keyword ranking using term frequency, rarity (IDF) and length normalisation.
- **RRF:** Reciprocal Rank Fusion, which merges ranked lists by position.
- **Recall@k:** whether the right item is in the top k results.
- **Grounding:** answers supported only by the provided context.
- **Structured output:** forcing the LLM to return JSON that matches a schema.
- **Golden set:** hand-labelled test questions with expected answers.
