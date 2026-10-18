# DocIntel interview prep

> **Golden rule:** only say numbers that appear in a `reports/benchmark_latest.md` you
> generated yourself, and say which setup produced them (embedding model, generator, number
> of questions). Until you've run the benchmark on your laptop, talk about the architecture
> and the method, not percentages.

---

## 1. Pitches

### 30 seconds (the "tell me about a project" opener)

> "DocIntel is a question-answering service over internal engineering and compliance
> documents that has to show its evidence. It combines vector search, for meaning, with
> BM25 keyword search, for exact identifiers like error codes, and merges them with
> Reciprocal Rank Fusion. The LLM must answer in a strict schema where every claim cites a
> chunk, and a deterministic verifier checks those citations, including the numbers, before
> anything is returned. If the documents don't have the answer, it refuses. I built a
> 40-question evaluation harness to measure all of that, and it runs in CI with a quality gate."

### 2 minutes (when they say "go deeper")

1. **Problem**: LLMs don't know company documents, and they hallucinate confidently. In
   policy and ops docs, a wrong number (a retention period, an SLA) is the worst failure.
2. **Retrieval**: I chunk by Markdown headings with parent breadcrumbs, so a procedure stays
   whole, and each chunk gets a content-hash ID. Dense search uses MiniLM embeddings in
   ChromaDB or Postgres with pgvector and an HNSW index. Sparse search is BM25 with a tokenizer
   that keeps identifiers like `ERR-KMS-009` intact. RRF fuses the two by rank, because cosine
   and BM25 scores aren't on the same scale.
3. **Generation**: the provider is pluggable (Gemini, Claude, or an offline baseline). The
   output is validated by a Pydantic schema: claims, chunk IDs, confidence and an explicit
   refusal field. On Claude I get structured output through a forced tool call. If the LLM
   errors, the system fails closed and refuses.
4. **Verification**: every cited ID must have been retrieved, every number in a claim must
   appear in the cited text, and the claim must overlap the evidence.
5. **Evaluation**: 40 labelled questions across single-hop identifiers, paraphrases,
   multi-hop and unanswerable near-misses. I measure Hit@k, Recall@k, MRR, answer accuracy,
   refusal and false-refusal rates, verifier pass rate, p95 latency, and an LLM judge. Every
   report records its exact setup.
6. **Engineering**: FastAPI with a lifespan startup, Streamlit, a 40-test pytest suite,
   Docker Compose with pgvector, and GitHub Actions running tests plus the benchmark with a
   recall gate.
7. **The lesson**: auditing my first version showed its benchmark was broken. Stale labels
   capped recall at 50%, and a fallback that never refused made citation accuracy look
   perfect. That's why I now treat the evaluation harness as production code.

### The "what broke and what did you learn" story (use STAR)

- **Situation**: My first benchmark showed hybrid search beating dense, with 100% citation accuracy.
- **Task**: Before putting it on my resume, I wanted to understand exactly what the numbers meant.
- **Action**: I traced each metric back to the code. I found (1) the golden set stored chunk
  IDs, which are content hashes, so after I edited the documents 4 of the 8 answerable
  questions pointed at IDs that no longer existed; and (2) with no API key, a fallback
  produced every answer by copying the top chunk with HIGH confidence, so it passed the
  verifier by construction and never refused. I relabelled the golden set by stable section
  numbers with a resolver that fails loudly, added an integrity test, made generation fail
  closed, expanded the set to 40 questions, and started recording the model and setup in
  every report.
- **Result**: The numbers I quote now are reproducible and come with their setup, and CI
  re-checks them on every push.
- **Learning**: An evaluation pipeline needs the same rigour as the system it measures. A
  perfect score is a reason to check, not to celebrate.

---

## 2. Resume bullets (fill the brackets from YOUR report, or drop the numbers)

```latex
\textbf{DocIntel: Hybrid RAG \& Evaluation Platform} $|$ Python, FastAPI, PostgreSQL (pgvector), ChromaDB, Gemini API, Docker, GitHub Actions
\begin{highlights}
  \item Built a hybrid retrieval pipeline fusing dense embeddings (\textbf{pgvector HNSW} / ChromaDB) and \textbf{BM25} keyword search via \textbf{Reciprocal Rank Fusion}, lifting Recall@3 on exact-identifier queries from [X]\% to [Y]\% on a 40-question benchmark.
  \item Enforced grounded answers with \textbf{Pydantic} structured output (claim-level chunk citations, explicit refusals) and a deterministic verifier that flags invented citations and numeric mismatches; [Z]\% refusal accuracy on unanswerable questions with Gemini.
  \item Shipped as a \textbf{FastAPI} service with \textbf{Docker Compose} and a 40-test \textbf{PyTest} suite; \textbf{GitHub Actions} CI re-runs the benchmark with a recall quality gate on every push.
\end{highlights}
```

Without numbers yet, swap the first bullet's ending for "...evaluated on a 40-question
golden set across exact-identifier, paraphrase, multi-hop and unanswerable tiers."

**Don't claim:** "zero hallucinations", "94% accuracy", "production users", or "scaled to
millions of documents". The corpus is 5 synthetic documents (30 chunks). Say so if asked.

---

## 3. Question bank with model answers

### Architecture and design

**Q: Walk me through the architecture.**
Use the 2-minute pitch, points 2 to 6. Draw: docs → chunker → (dense ‖ sparse) → RRF → [re-rank] → LLM (schema) → verifier → API.

**Q: Why hybrid search instead of only vectors?**
Embeddings capture meaning but blur exact tokens: `ERR-KMS-009` becomes roughly "an
encryption error", so a general encryption section can outrank the exact error spec. BM25
rewards rare exact tokens but misses paraphrases like "stay logged in" vs "session duration".
Hybrid gets both. My eval splits results by query type, so I can show where each one wins.

**Q: Why RRF and not a weighted average of scores?**
Cosine is roughly 0 to 1, BM25 is unbounded and its range changes per query and per corpus,
so any normalisation is fragile. RRF uses only ranks: Σ 1/(60 + rank). It needs no tuning,
it's robust, and it rewards chunks both engines agree on. A weighted, tuned fusion can beat
it, but only with labelled data to tune on.

**Q: What is k = 60?**
A smoothing constant from the original RRF paper (Cormack et al., 2009). It shrinks the gap
between neighbouring ranks so one engine's #1 can't dominate. 1/61 vs 1/62 is a small difference.

**Q: Why ChromaDB *and* pgvector?**
Chroma is zero-setup for local development. pgvector is what I'd run in production: vectors
next to the relational data, SQL filters and joins, transactions, backups, one less system.
Both sit behind the same interface, so it's a config switch, and I can benchmark one against
the other.

**Q: Why a pluggable LLM provider?**
Vendor independence and cost control. Gemini has a free tier, Claude is paid, and tests run
offline. Each provider maps the same Pydantic schema to its own structured-output feature
(`response_schema` for Gemini, a forced tool call for Claude).

### Chunking and ingestion

**Q: How do you chunk, and why?**
By Markdown headings, so each policy or procedure stays whole. A heading stack builds
breadcrumbs that are indexed with the body. Long sections become line-boundary windows with
15% overlap. Headings inside code fences are ignored.

**Q: Chunk size trade-offs?**
Smaller chunks give precise retrieval but can lose context, and you need more of them. Bigger
chunks carry more context but add noise, dilute the embedding, and MiniLM truncates at about
256 tokens. I cap at 1,000 characters (about 250 tokens).

**Q: How would you handle PDFs, tables and scanned documents?**
Today: pypdf text per page. Better: a layout-aware parser (pdfplumber, unstructured, or a
document AI service) to recover headings and tables. Keep tables as Markdown tables in one
chunk, and add OCR for scans.

**Q: Why content-hash IDs?**
Deterministic: re-ingesting creates no duplicates. And if the content changes, the ID changes,
so a stored citation can never point at different text.

### Embeddings and vector search

**Q: What is an embedding? Cosine similarity?**
A learned vector where similar meanings land close together. Cosine measures the angle
between two vectors: 1 means the same direction, 0 means unrelated.

**Q: What is HNSW?**
A layered proximity graph for approximate nearest-neighbour search. You descend greedily from
sparse top layers to the dense bottom one. It's sub-linear and approximate. The knobs are M,
ef_construction and ef_search, trading recall for speed.

**Q: Which embedding model and why?**
all-MiniLM-L6-v2: 384 dimensions, free, and fast on CPU through ONNX, which is good for
reproducible benchmarks. Gemini's gemini-embedding-001 is the higher-quality option. I'd
compare them on the same golden set before switching. One collection or table per model,
since you can't mix dimensions.

### BM25

**Q: Explain BM25.**
For each query term: IDF (rarer terms count more) × saturated term frequency (k1, diminishing
returns) with length normalisation (b, so long chunks don't win just by being long).

**Q: Why a custom tokenizer?**
The default splitting would break `ERR-KMS-009` into pieces and keep "minutes." with its
full stop. Mine keeps identifiers whole, also emits their parts, strips trailing punctuation
and drops stopwords.

### Generation, hallucination and verification

**Q: How do you reduce hallucinations?**
Four layers: retrieval quality; a prompt that restricts the model to the context; a schema
that forces claim-level citations and gives it an explicit way to refuse; and a deterministic
verifier. Plus fail closed on errors. It **reduces and detects** hallucination; it doesn't
eliminate it.

**Q: What does the verifier check, and what are its limits?**
Provenance (cited IDs were retrieved), numbers (every number in the claim appears in the
evidence) and keyword overlap. It's lexical, so faithful paraphrases can be flagged and
meaning-twisting claims that reuse the same words can pass. Next steps: NLI entailment, or an
LLM judge in the request path for high-stakes answers.

**Q: How do you get structured JSON from Claude?**
Define a tool whose input_schema is the Pydantic model's JSON Schema, with refs inlined, force
it with tool_choice, then validate the tool input with Pydantic.

**Q: What happens when the LLM API is down or rate limited?**
Retries with exponential backoff and jitter on 429/503. If it still fails, it returns a
refusal with the error recorded. It never silently swaps to something weaker. In production
I'd add a circuit breaker and a secondary provider.

**Q: Why temperature 0?**
For factual extraction you want the most likely answer and repeatable behaviour. Creativity
is a bug here.

### Evaluation

**Q: How did you evaluate it?**
40 hand-labelled questions: 15 single-hop (identifiers and paraphrases), 15 multi-hop, 10
unanswerable (including near-misses). Retrieval: Hit@k, Recall@k, MRR. Answers: keyword
accuracy, refusal accuracy, false-refusal rate, verifier pass rate, and an LLM judge for
faithfulness and relevance. Latency p50 and p95. Each report records the setup and git
commit, and CI fails if recall drops below a threshold.

**Q: What's the RAG triad?**
Context relevance (did retrieval find the right text?), groundedness or faithfulness (is the
answer supported by that text?) and answer relevance (does it answer the question?). My
retrieval metrics cover the first; the verifier and judge faithfulness cover the second; judge
relevance covers the third.

**Q: Is 40 questions enough?**
It's enough to catch regressions and see direction, not to claim statistical significance. A
one-question change is 2.5 points. I'd grow it from real user questions, and I'd have someone
other than the document author write some of them.

**Q: Why measure false refusals?**
A system that refuses everything scores 100% on refusal accuracy and is useless. Over-caution
is a failure too, so you report both.

**Q: Problems with LLM-as-judge?**
Self-preference bias when it's the same model family, inconsistency, position and verbosity
bias, and cost. Mitigations: a different model as judge, temperature 0, a strict rubric with
a reference answer, and hand-checking a sample.

### API, production and scaling

**Q: Why FastAPI? What's the lifespan for?**
Typed validation and automatic OpenAPI docs. The lifespan loads the heavy objects once at
startup. Blocking SDK calls go through a threadpool so the event loop stays responsive.

**Q: How would you scale this to millions of documents and many users?**
Ingestion as a batch or streaming job with incremental re-indexing (the content hashes make
that easy). pgvector with HNSW (or a managed vector DB), metadata filters and partitioning.
BM25 moved to OpenSearch or Elasticsearch, or Postgres full-text search. Stateless API
replicas behind a load balancer. A cache for embeddings and frequent queries. Async LLM calls
with timeouts. Observability: per-stage latency, refusal rate and verifier flag rate as metrics.

**Q: Security concerns?**
Prompt injection hidden in documents (the context is treated as data, the schema constrains
output, and the verifier checks citations). Access control: filter retrieval by the user's
permissions **before** generation, so the LLM never sees documents the user can't. Secrets
stay in env vars or a secret manager, never in code. PII redaction at ingestion. Rate
limiting on the API.

**Q: How does CI work here?**
On every push: a pgvector service container, pytest (offline, including the real pgvector
test), the benchmark with MiniLM and a recall gate, the report uploaded as an artifact, and a
Docker build.

### Behavioural and honesty

**Q: Did you use AI tools to build this?**
"Yes. I used AI coding assistants to move faster, the way most teams do now. I own the
design decisions, and I audited the first version line by line. That's how I found the
broken benchmark. I can explain or rewrite any part of it." Then offer to whiteboard RRF or
the verifier.

**Q: What would you do next?**
Real documents (for example AWS Well-Architected or Australian government policy), a
semantic verifier using NLI, query rewriting for multi-hop questions, permission-aware
retrieval, and online monitoring of refusal and flag rates.

**Q: Hardest bug?**
The stale golden-set labels. Use the STAR story above.

---

## 4. Whiteboard drills (practise until you can do them cold)

1. Draw the architecture from memory in 60 seconds.
2. Compute RRF for: dense [A, B, C], sparse [B, D, A] with k = 60. (B 0.03252, A 0.03227, D 0.01613, C 0.01587)
3. Write `reciprocal_rank_fusion()` in about 15 lines of Python.
4. Given expected {A, B} and retrieved [X, A, Y]: Hit@3 = 1, Recall@3 = 0.5, MRR = 0.5.
5. Write the pgvector query for the top-3 by cosine.
6. Explain why `cos((1,0), (0.8,0.6)) = 0.8`.
7. List the verifier's three checks, with one false positive and one false negative each.
