# DocIntel learning guide: from zero to "I could rebuild this"

This guide teaches every idea and tool in DocIntel from the basics, in the order the data
flows through the system. Each stage has four parts:

1. **The idea in plain English**, with an everyday comparison
2. **How DocIntel does it**: which file, and what the code does
3. **Try it**: a command to run, and what to look for in the output
4. **Check yourself**: questions you should be able to answer out loud before moving on

Don't rush. If you can answer every "check yourself" question without looking, you can
handle a technical interview on this project.

---

## Part 0. The big picture

### 0.1 The problem

A large language model (LLM) such as Gemini or Claude has read a huge amount of public
text. It has never read **your company's** documents, though: your error codes, your
retention rules, your SLA numbers. Ask it "What does ERR-KMS-009 mean?" and it will
either say it doesn't know or, worse, **make up** a confident answer. A made-up answer is
called a **hallucination**.

### 0.2 The fix: RAG (Retrieval-Augmented Generation)

Think of an **open-book exam**. The student (the LLM) is clever but doesn't know your
course notes. So before each question you:

1. **Retrieve**: find the 3 most relevant pages in the notes.
2. **Augment**: hand those pages to the student with the question.
3. **Generate**: the student answers *from those pages*.

That is RAG. The LLM's general knowledge is used for *reading and writing*; the
*facts* come from your documents.

### 0.3 What makes DocIntel more than a basic RAG demo

| Basic RAG demo | DocIntel |
|---|---|
| One search method (vectors) | **Hybrid search**: vectors (meaning) + BM25 (exact words), fused with **RRF** |
| Trusts the LLM's answer | Forces a **structured answer** where every claim cites a chunk, then a **verifier** checks the citations |
| Always answers | **Refuses** when the documents don't contain the answer |
| "It looked fine on 3 questions" | **Evaluation harness**: 40 labelled questions and a dozen metrics, saved with the exact setup |
| Notebook | **FastAPI** service, **Streamlit** UI, **Docker**, **tests**, **CI** |

### 0.4 One question, end to end

Question: *"What does error code ERR-KMS-009 indicate?"*

1. **Chunker** (done once, ahead of time): the security document was split into sections.
   Section 3.1 *Encryption at Rest* became chunk `011e99a4f18d`.
2. **Dense search**: the question becomes a vector, and the nearest chunk vectors are found
   (things *about* encryption and keys).
3. **Sparse search**: BM25 looks for the exact token `err-kms-009`, which only one chunk contains.
4. **RRF** merges both ranked lists. Chunk `011e99a4f18d` is near the top of both, so it wins.
5. **Generator**: Gemini/Claude gets the top 3 chunks and must return JSON like
   `{"claims":[{"statement":"ERR-KMS-009 is emitted when a decryption request fails...",
   "supporting_chunk_ids":["011e99a4f18d"]}], ...}`.
6. **Verifier**: was `011e99a4f18d` really retrieved? Do the claim's numbers and words appear
   in it? → `PASS`.
7. **API/UI** returns the answer, the claims, the sources and the audit.

Keep this picture in your head. Everything below is one box in it.

---

## Part 1. The tools, explained for a beginner

| Tool | What it is | Why DocIntel uses it | Where |
|---|---|---|---|
| **Python virtual env (`venv`)** | A private folder of packages just for this project | So DocIntel's versions don't clash with other projects | `python -m venv .venv` |
| **pip + requirements.txt** | Package installer + the list of packages | One command installs everything | `requirements.txt` |
| **`.env` file** | A text file of settings and secrets, never committed | API keys stay off GitHub | `.env.example` |
| **Pydantic** | Defines data shapes as Python classes and **validates** data against them | The LLM's JSON must match `GroundedAnswer`, or it raises an error | `app/generation/prompts.py` |
| **pydantic-settings** | Pydantic for configuration: reads env vars and `.env` into a typed object | One place for every setting, with types and defaults | `app/config.py` |
| **dataclass** | A lightweight class for holding data | `DocumentChunk` | `chunker.py` |
| **Protocol** | Describes an interface ("anything with `embed_query()` counts") | Swap MiniLM/Gemini, Chroma/pgvector, Gemini/Claude without changing callers | `embeddings.py`, `vector_store.py`, `llm.py` |
| **ChromaDB** | An embedded vector database (just files on disk) | Zero-setup dense search | `vector_store.py` |
| **PostgreSQL + pgvector** | The world's most popular open-source SQL database, plus an extension that adds a `vector` column type and nearest-neighbour search | Production-style vector store: SQL, transactions, backups, one database for everything | `vector_store.py`, `db/init.sql` |
| **ONNX Runtime** | Runs ML models fast on CPU without PyTorch | Runs MiniLM embeddings locally for free | via `chromadb` |
| **rank-bm25** | A small library implementing BM25 | Keyword search | `sparse.py` |
| **google-genai / anthropic** | Official SDKs for Gemini and Claude | Generation + LLM judge | `llm.py` |
| **FastAPI** | A Python web framework for APIs, with automatic validation and docs | `POST /v1/query` | `app/api/main.py` |
| **Uvicorn** | The server that runs a FastAPI app | `uvicorn app.api.main:app` | |
| **Streamlit** | Turns a Python script into a web page | Demo UI | `ui/streamlit_app.py` |
| **pytest** | Python's standard test runner | 47 automatic checks | `tests/` |
| **Docker** | Packages the app plus everything it needs into an **image**; runs it as a **container** that behaves the same everywhere | "Works on my machine" → works anywhere | `Dockerfile` |
| **Docker Compose** | Starts several containers together from one YAML file | db + api + ui with one command | `docker-compose.yml` |
| **Git / GitHub** | Version history / hosting | Portfolio + CI | `.git`, `.gitignore` |
| **GitHub Actions** | Runs commands on GitHub's servers on every push | Tests + benchmark + Docker build automatically | `.github/workflows/ci.yml` |

**Check yourself**
- Why is `.env` in `.gitignore` but `.env.example` committed?
- What's the difference between a Docker *image* and a *container*?
- What does a `Protocol` let you do that a normal `if provider == ...` chain doesn't?

---

## Part 2. Stage by stage

### Stage 1. Loading and chunking (`app/ingestion/loader.py`, `chunker.py`)

**The idea.** You can't give the LLM a whole library, and search works better on focused
pieces. So documents are cut into **chunks**. *How* you cut matters a lot:

- **Naive fixed-size splitting** (every 500 characters) cuts lists and procedures in half.
  Imagine a recipe where steps 1-3 are in one chunk and steps 4-6 in another: retrieval
  might return only half the recipe.
- **Structure-aware splitting** cuts at **headings**, so each section (one policy, one
  error-code list) stays whole.

**How DocIntel does it**

1. `loader.py` reads `.md` files as they are. For `.pdf` it uses **pypdf** to pull out the
   text page by page, and each page becomes a `## Page N` section (PDFs don't reliably mark
   headings, so pages are the honest unit).
2. `split_sections()` walks the file line by line:
   - A line like `### 3.1 Encryption at Rest` starts a new section.
   - It keeps a **stack** of headings, so it always knows the full path: H1 > H2 > H3.
   - Lines inside ```` ``` ```` code fences are never treated as headings (a `# comment` in a
     bash snippet isn't a heading). The old version had this bug.
3. Each section's **breadcrumb** (for example `Enterprise Cloud Security ... > 3. Cryptography &
   Data Protection > 3.1 Encryption at Rest (KMS & CMK)`) is stored and also **indexed with the
   text**. So a chunk whose parent heading says "Cryptography" can be found by a question about
   cryptography, even if the body never uses the word.
4. Sections longer than 1,000 characters are split into **windows of whole lines**, each
   repeating the last ~15% of the previous window (the **overlap**). That way a fact near a
   boundary appears in both windows.
5. **Chunk IDs**: `SHA-256(doc_id | breadcrumb | part | full text)`, first 12 hex characters.
   - **SHA-256** is a hash function: same input → same 64-character fingerprint; change one
     character → a completely different fingerprint.
   - Same content → same ID, so re-ingesting creates no duplicates (**deduplication**).
   - Changed content → new ID, so an old citation can never silently point at new text.
     The old version hashed only the first 64 characters, so an edit later in the section
     kept the old ID.
6. `section_number` ("3.1") is pulled out of the heading. The golden set uses it as a
   **stable label**. More on why in Stage 8.

**Try it**
```powershell
python -m app.ingestion.chunker
```
You'll see 30 chunks from 5 documents, each with its ID, size and breadcrumb. Open
`data/processed/chunks.json` and find chunk `011e99a4f18d`.

Edit one word near the end of section 3.1 in `data/raw/cloud_security_standard.md` and run
it again: that chunk's ID changes and no other ID does. Then undo the edit.

**Check yourself**
- Why split by headings instead of every N characters?
- What is the overlap for, and what's the cost of making it bigger?
- Why does a content change *have* to change the chunk ID?
- Why is the breadcrumb indexed together with the body?
- How would you chunk a PDF that has real headings? (Answer: detect them from font size
  with a layout-aware parser such as `pdfplumber` or `unstructured`, then reuse the same
  heading logic.)

---

### Stage 2. Embeddings and dense (vector) search (`embeddings.py`, `vector_store.py`, `dense.py`)

**The idea: embeddings.** An embedding model turns text into a list of numbers, a
**vector**. It's trained so that texts with similar *meaning* get similar vectors.
"How long can a developer stay logged in?" and "maximum session duration for developer
roles is 60 minutes" share few words but land close together.

Think of a map where every sentence is a pin, and sentences about the same topic are pinned
near each other. DocIntel's MiniLM map has **384 dimensions** instead of 2, but the idea is
the same.

**Cosine similarity**: how "close" two vectors are, measured by the **angle** between them.
1 = same direction (same meaning), 0 = unrelated.

Tiny example with 2-dimensional vectors:
- a = (1, 0), b = (0.8, 0.6) → cos = (1·0.8 + 0·0.6) / (|a|·|b|) = 0.8 / (1·1) = **0.8** (close)
- a = (1, 0), c = (0, 1) → cos = **0** (unrelated)

**Cosine distance** = 1 − cosine similarity. Vector databases sort by distance, smallest first.

**The models DocIntel can use**

| Provider | Model | Dimensions | Cost | Notes |
|---|---|---|---|---|
| `minilm` (default) | all-MiniLM-L6-v2 | 384 | free, local CPU | A small 6-layer transformer, run through ONNX Runtime. Inputs longer than about 256 tokens get cut off, which is another reason to keep chunks small. |
| `gemini` | gemini-embedding-001 | 768 (we request this) | free tier | Uses `RETRIEVAL_DOCUMENT` for chunks and `RETRIEVAL_QUERY` for questions, so each side is optimised for search |
| `hashing` | none | 384 | free | **Test-only.** Hashes words into slots. No meaning at all, so **never quote its numbers** |

**Approximate nearest-neighbour search (HNSW).** Comparing the question with every chunk is
fine for 30 chunks, but slow for 30 million. **HNSW (Hierarchical Navigable Small World)**
builds a layered graph: the top layers have a few long-distance links (like motorways),
the bottom layer has all points with short links (like local streets). A search starts at
the top, greedily moves closer to the query, and drops a layer each time, so it only
visits a small part of the data. It's *approximate*: very fast, and it occasionally misses
the true nearest neighbour. Tuning knobs: `M` (links per node), `ef_construction`
(effort while building) and `ef_search` (effort while querying; higher means more accurate
but slower).

**Two vector stores, one interface**

- **ChromaDB**: embedded, so it's just files in `data/chroma_db/<provider>/`. Zero setup.
  There's one folder per embedding model, so 384-dim and 768-dim vectors never mix (the old
  version could crash on this).
- **PostgreSQL + pgvector**: a real database server.
  ```sql
  CREATE TABLE chunks_minilm (chunk_id TEXT PRIMARY KEY, ..., embedding vector(384));
  CREATE INDEX ... USING hnsw (embedding vector_cosine_ops);
  SELECT chunk_id, 1 - (embedding <=> $query) AS similarity
  FROM chunks_minilm ORDER BY embedding <=> $query LIMIT 3;
  ```
  `<=>` is pgvector's **cosine distance** operator. (`<->` is Euclidean distance, `<#>` is
  negative inner product.) `ORDER BY embedding <=> ... LIMIT k` is what lets Postgres use
  the HNSW index.
- Both have `sync()`, which upserts current chunks and **deletes stale ones** (chunks whose
  content changed), and `search()`. `DenseRetriever.index()` skips re-embedding when the
  store already holds exactly the current chunk IDs.

**Why pgvector in production?** Your vectors live next to your normal data in SQL, so you get
transactions, backups, access control, joins and metadata filters (`WHERE doc_id = ...`),
with one fewer system to run. A dedicated vector DB (Pinecone, Qdrant, Weaviate) can win at
very large scale or with specialised features.

**Try it**
```powershell
python -m app.retrieval.dense
```
With MiniLM, "How long can a developer stay logged in?" should rank section 2.1 near the top
even though "logged in" isn't in it.

With Docker: `docker compose up db`, set `VECTOR_BACKEND=pgvector` in `.env`, and run it again.
Then look at the table:
`docker compose exec db psql -U postgres -d docintel_db -c "\d chunks_minilm"`.

**Check yourself**
- Explain cosine similarity with a 2-D example.
- Why can't you put 768-dim vectors into a 384-dim column?
- What does HNSW trade away to be fast?
- When would you choose pgvector over Chroma, and the other way round?
- Why does Gemini embedding use different task types for documents and queries?

---

### Stage 3. BM25 sparse (keyword) search (`sparse.py`)

**The idea.** BM25 is the classic search-engine formula (used by Elasticsearch and
OpenSearch). For each query word, it asks:

1. **How often** is the word in this chunk? (term frequency, TF) More is better, with
   **diminishing returns**: the 10th mention adds much less than the 1st. Controlled by `k1` (1.5).
2. **How rare** is the word across all chunks? (inverse document frequency, IDF) Rare words
   matter more. "error" is in many chunks; "err-kms-009" is in one, so it's a strong signal.
3. **How long** is the chunk? Long chunks mention everything a bit, so they're penalised.
   Controlled by `b` (0.75; 0 = no penalty, 1 = full).

Formula, for each query term q:
`IDF(q) × tf × (k1 + 1) / (tf + k1 × (1 − b + b × chunk_length / average_length))`

It's called **sparse** because a document is represented by the few words it contains (most
of the vocabulary is zero), unlike a **dense** 384-number embedding.

**Why it matters here.** Embedding models read `ERR-KMS-009` as roughly "some error code
about KMS". BM25 sees an exact, rare token. For identifiers (error codes, config keys,
header names) BM25 is very strong. For paraphrases ("stay logged in" vs "session duration")
it's weak. That's exactly why you want **both**.

**DocIntel's tokenizer** (the step that turns text into words):
- lowercases and keeps identifiers whole: `ERR-KMS-009` → `err-kms-009`
- *also* adds the pieces, `err`, `kms`, `009`, so a question that says just "KMS" still matches
- never ends a token with punctuation. The old version turned "60 minutes." into
  `minutes.`, which then didn't match `minutes`.
- drops stopwords ("the", "what", "is") that carry no signal

**Try it**
```powershell
python -m app.retrieval.sparse
```
Notice the printed tokens and how far ahead the #1 BM25 score is for ERR-KMS-009.

**Check yourself**
- What do `k1` and `b` control? What happens with b = 0?
- Why does a rare word count more than a common word?
- Give one query where BM25 beats embeddings, and one where it loses.

---

### Stage 4. Reciprocal Rank Fusion (`fusion.py`, `hybrid.py`)

**The idea.** You now have two ranked lists. How do you merge them? You can't just add the
scores: cosine is roughly 0 to 1, while BM25 might be 12.7 for one query and 3.1 for another.
They're different units, like adding kilograms to kilometres.

**RRF ignores the scores and uses only the positions:**

`RRF(chunk) = Σ over lists of 1 / (k + rank)`, with k = 60

Worked example (k = 60):

| Chunk | Dense rank | Sparse rank | RRF |
|---|---|---|---|
| B | 2 | 1 | 1/62 + 1/61 = 0.01613 + 0.01639 = **0.03252** |
| A | 1 | 3 | 1/61 + 1/63 = 0.01639 + 0.01587 = **0.03227** |
| D | none | 2 | 1/62 = **0.01613** |
| C | 3 | none | 1/63 = **0.01587** |

Final order: B, A, D, C. **Agreement between engines wins.** k = 60 comes from the original
paper (Cormack, Clarke and Büttcher, 2009). A big k flattens the difference between rank 1
and rank 2, so one engine's #1 can't dominate on its own.

`hybrid.py`: in `hybrid` mode, each engine returns its top 10 (`candidate_pool`), RRF fuses
them, and the top `k` (3) go to the generator.

**A real example from your own benchmark (5 Dec 2026).** For "What does error code ERR-KMS-009 indicate?",
BM25 ranked the right chunk #1 (score 1/61 = 0.0164), but the dense search ranked it low or not at all. Three
loosely related chunks appeared in both lists, each scoring roughly 1/(60+a) + 1/(60+b), about 0.03, and pushed
the right chunk out of the top 3. Agreement beat one strong signal. The cross-encoder re-ranker (Stage 5) fixed it.

**Try it**: `python -m app.retrieval.fusion` prints exactly the table above. The test
`test_rrf_matches_hand_calculation` checks it to 6 decimal places.

**Check yourself**
- Calculate RRF by hand for a chunk ranked 1st by dense and absent from sparse.
- Why not normalise BM25 to 0..1 and average? (Its maximum changes with every query and
  every corpus update.)
- What does a larger k do?

---

### Stage 5. Re-ranking (optional) (`reranker.py`, mode `hybrid_rerank`)

**The idea.** Embedding search is a **bi-encoder**: the question and each chunk become
vectors *separately*, and are compared afterwards. That's fast, because chunk vectors are
computed once, but the model never sees the two texts side by side.

A **cross-encoder** reads `[question] + [chunk]` *together* and outputs one relevance score.
It's much more accurate, but you'd have to run it once per chunk per question, which is too
slow for a whole corpus. So it's used only to **re-order** the ~10 fused candidates.

Think of it as a quick CV screen (bi-encoder) followed by an interview for the shortlist
(cross-encoder).

DocIntel uses `cross-encoder/ms-marco-MiniLM-L-6-v2` (trained on Microsoft's MS MARCO search
data). It needs `pip install -r requirements-rerank.txt` (PyTorch, about 1 GB), so it's optional.

**Check yourself**: Why not use the cross-encoder for everything? Where does the extra
latency show up?

---

### Stage 6. Grounded generation and structured output (`prompts.py`, `llm.py`, `generator.py`)

**The idea.** We control the LLM in three ways:

1. **The prompt** (`GROUNDED_SYSTEM_INSTRUCTION`): use only the context, cite every claim,
   copy numbers exactly, refuse if the answer isn't there.
2. **The output schema** (`GroundedAnswer`): the model can't just write prose. It must return
   JSON with `has_sufficient_context`, `direct_answer`, `claims[]` (each with
   `supporting_chunk_ids`), `confidence_level` (HIGH/MEDIUM/LOW/REFUSAL) and `refusal_reason`.
   This is **structured output**. Pydantic then **validates** it, so a malformed answer raises
   an error instead of reaching the user.
3. **Temperature 0**: temperature controls randomness. 0 means the most likely next word
   every time, which is what you want for factual Q&A.

**One interface, three providers** (`llm.py`):
- **Gemini**: `response_mime_type="application/json"` and `response_schema=GroundedAnswer`.
- **Claude**: there's no `response_schema` parameter, so DocIntel defines a **tool** called
  `submit_answer` whose `input_schema` is the JSON Schema of `GroundedAnswer`, and **forces**
  Claude to call it (`tool_choice`). The tool call's input *is* the structured answer.
  `inline_json_schema()` flattens Pydantic's `$defs`/`$ref` so the schema is self-contained.
- **Offline**: no LLM. A transparent **extractive baseline** picks the single line in the
  retrieved chunks that covers the most question keywords, and **refuses** if it covers less
  than 50%. It exists so tests and CI run with no API key. It's always labelled
  `offline-extractive` in reports.

**Retries with backoff** (`_with_retries`): if the API says 429 (rate limited) or 503, wait
`min(cap, base × 2^attempt) × random(0.5, 1.5)` and try again, up to 4 times. The
**jitter** (the random factor) stops many clients retrying at exactly the same moment.

**Fail closed.** If the LLM call still fails, DocIntel returns a **refusal** that records the
error. The old version quietly switched to a fallback that always answered with HIGH
confidence, and that's exactly why its old benchmark looked perfect.

**Try it**: `python -m app.generation.generator` (offline): one answer, one refusal. With a
Gemini key in `.env` and `LLM_PROVIDER=gemini`, ask the same questions in the UI.

**Check yourself**
- What are the three layers that keep the model grounded?
- How do you get structured JSON out of Claude, given it has no `response_schema`?
- What does "fail closed" mean and why is it the right default here?
- Why temperature 0?

---

### Stage 7. The citation verifier (`verifier.py`)

**The idea.** Don't trust, verify. After generation, deterministic code (no AI) checks each claim:

| Check | Question it asks | Catches |
|---|---|---|
| **Provenance** | Was every cited chunk ID actually retrieved for this question? | The model inventing `[a1b2c3d4e5f6]` |
| **Numbers** | Does every number in the claim appear in the cited chunk(s)? | "keys rotate every **90** days" when the text says 365. Wrong numbers are the most damaging error in policy documents |
| **Overlap** | Do at least 35% of the claim's content words appear in the cited chunk(s)? | A claim citing an unrelated chunk |

The overlap check uses the **union** of all chunks a claim cites, so a multi-hop claim
citing two chunks isn't unfairly flagged (the old version checked each chunk separately).
Inline `[chunk_id]` citations in `direct_answer` are checked too. A refusal has status
`REFUSAL` and is not counted as a citation pass.

**Limits, and you must say these in interviews.** It's **lexical** (word-based):
- A correct paraphrase with different words can be **flagged** (a false alarm).
- A claim that reuses the chunk's words but twists the meaning can **pass**.

The semantic second opinion is the **LLM-as-judge** in the eval harness. A production next
step would be an **NLI** (natural language inference) model that classifies "does this text
*entail* this claim?"

**Try it**: `python -m app.generation.verifier` shows a PASS and a FLAGGED report
(hallucinated ID + numeric mismatch).

**Check yourself**: Name the three checks. Give one false positive and one false negative.
How would you make the verifier semantic?

---

### Stage 8. Evaluation (`golden_set.json`, `metrics.py`, `run_eval.py`)

**The idea.** "I tried three questions and it looked fine" is a *vibe check*. A change that
fixes one question can quietly break five others. An **evaluation harness** is a fixed
exam you re-run after every change, the way unit tests work for normal code.

**The golden set: 40 hand-labelled questions**

| Tier | Count | Purpose | Example |
|---|---|---|---|
| Single-hop, exact identifier | 7 | Codes that embeddings blur | "What does ERR-INGEST-704 mean?" |
| Single-hop, natural language | 8 | Paraphrases that BM25 misses | "How much data can the payments system afford to lose after a disaster?" (→ RPO 5 minutes) |
| Multi-hop | 15 | Needs two sections, sometimes two documents | "What 5xx rate fires a critical alert, and what 5xx rate on a canary triggers rollback?" |
| Unanswerable | 10 | Must refuse. 6 are **near-misses**: the topic exists but the fact doesn't | "What is the RTO for Tier-4 systems?" (only tiers 1 to 3 exist) |

**Labels are section numbers, not chunk IDs.** Example: `"backup_disaster_recovery.md#1.1"`.
`resolve_sections()` maps them to chunk IDs at run time and **errors** if a label matches
nothing.

*Why this matters, a real bug from this project:* the old golden set stored raw chunk IDs.
Those IDs are content hashes, so when the documents were edited, **4 of the 8 answerable
questions pointed at IDs that no longer existed**. Those 4 could never be "found", which
capped recall at 50%. The old "37.5% vs 50%" numbers were measuring a broken exam.

**Metrics** (all in `metrics.py`, all unit-tested)

| Metric | Meaning | Tiny example |
|---|---|---|
| **Hit@k** | At least one right chunk in the top k? | Expected {A}; got [X, A, Y] → 1 |
| **Recall@k** | Share of the expected sections found (matters for multi-hop) | Expected {A, B}; got [X, A, Y] → 0.5 |
| **MRR** | Mean of 1 / (rank of the first right chunk) | First right at rank 2 → 0.5 |
| **Answer accuracy** | All reference keywords present in the answer | Reference "60 minutes" |
| **Refusal accuracy** | Refused the unanswerable ones | 8 of 10 → 80% |
| **False refusal rate** | Refused answerable ones (over-cautious) | Being *too* safe is also a failure |
| **Verifier pass rate** | Share of non-refusal answers that PASS | |
| **p50 / p95 latency** | Median, and the time that 95% of queries beat | p95 shows the slow tail that users feel |
| **LLM-as-judge** | An LLM scores faithfulness (1 to 5), relevance (1 to 5) and correctness against the reference | `--judge` |

Results are split by query type, so you can see *where* hybrid helps (identifiers) and
*where* dense helps (paraphrases).

**Reproducibility.** Every report records the timestamp, git commit, embedding model,
vector store, generator, prompt version, k and RRF settings. A number without its setup is
meaningless.

**LLM-as-judge caveats**: a judge from the same model family can favour its own style
(**self-preference bias**); judges can be inconsistent; and they cost API calls. Mitigations:
temperature 0, a strict rubric, a reference answer, and spot-checking a sample by hand.

**CI quality gate**: `--fail-under-recall 60` makes the run exit with an error if hybrid
recall drops below 60%. In GitHub Actions that turns the build red. It's a **regression test
for AI quality**.

**Try it**
```powershell
python -m app.evaluation.run_eval
type reports\benchmark_latest.md
```

**Check yourself**
- Hit@k vs Recall@k vs MRR: when do they disagree?
- Why include unanswerable *near-miss* questions?
- Why is a false refusal also a failure?
- Why label by section rather than chunk ID?
- What's wrong with judging Gemini's answers using Gemini?

---

### Stage 9. The API (`app/api/main.py`)

**The idea.** A Python function isn't a product. An **HTTP API** lets any app (a web page,
Slack bot or another service) send a question and get JSON back.

- **FastAPI** validates input using Pydantic: `top_k` must be 1 to 10, and `mode` must be one of
  four values (a `Literal`). Bad input gets an automatic **422** response with details.
  Interactive docs are generated at `/docs` (OpenAPI/Swagger).
- **Lifespan handler**: heavy objects (embedding model, BM25 index, vector store connection,
  LLM client) are built **once** at startup and kept on `app.state`. Building them per
  request would be very slow. (`@app.on_event("startup")`, used before, is deprecated.)
- **`run_in_threadpool`**: the endpoint is `async`, but retrieval and LLM SDK calls are
  *blocking*. Running them in a worker thread stops one slow request from freezing the
  server's event loop.
- Endpoints: `POST /v1/query`, `GET /v1/chunks/{id}` (show a cited source), `GET /v1/eval/latest`
  and `GET /v1/health`. Health is used by Docker's `HEALTHCHECK` and by load balancers.
- `/v1/` in the path is **versioning**: you can ship `/v2/` later without breaking clients.

**Try it**: `uvicorn app.api.main:app --port 8000`, open http://localhost:8000/docs, then
"Try it out" on `/v1/query`. Send `"top_k": 50` and watch the 422.

**Check yourself**: What's a lifespan handler for? Why `run_in_threadpool`? What does 422 mean?

---

### Stage 10. The UI (`ui/streamlit_app.py`)

The UI has three tabs: **Ask** (the answer with numbered citations, the verifier's verdict on each
claim, and source cards showing why each chunk ranked where it did: BM25 rank, vector rank, RRF score),
**Benchmark** (reads the reports in `reports/` and charts Recall@3 by search strategy) and **Documents**
(the indexed corpus). The look comes from `.streamlit/config.toml` (theme) and `ui/theme.css`.

Streamlit reruns the whole script on every click. `@st.cache_resource` keeps the retriever
and generator alive between reruns. The file is deliberately **not** called `app.py`: a
script named `app.py` would shadow the `app` package and break every `from app...` import.
The old version needed a hack to work around this.

---

### Stage 11. Testing (`tests/`)

**The idea.** Tests are code that checks code. Run `pytest` before every commit; if something
breaks, you know immediately and exactly where.

- **Offline by design**: tests use the hashing embedder, the offline generator and a temporary
  folder (`conftest.py` fixtures). There are no keys, downloads or network calls, so they run
  anywhere, including CI.
- **Fakes**: to test the Claude code path without paying or calling the network, the test
  replaces the Anthropic client with a fake that returns a canned `tool_use` block
  (`monkeypatch`). Same idea for a "broken LLM" that proves fail-closed works.
- What's covered: chunker (fences, breadcrumbs, IDs, overlap), tokenizer, BM25, RRF maths,
  rerank mode, the verifier's checks, generator refusals, provider parsing, retry backoff,
  metrics, golden-set integrity (every label resolves and every keyword exists in its source),
  an eval smoke run, API endpoints and validation, and a real pgvector round trip (when a
  database is available).

**Check yourself**: What's a fixture? Why are tests offline? What's a fake/mock and why use one?

---

### Stage 12. Docker and Compose (`Dockerfile`, `docker-compose.yml`)

- **Dockerfile** = the recipe for an image: start from `python:3.11-slim`, install
  requirements (as a separate **layer**, so it's cached until requirements change), **bake the
  MiniLM model into the image** so the container never downloads at runtime, copy the code,
  build the chunks, run as a **non-root user** (security), add a `HEALTHCHECK`, then start Uvicorn.
- **Compose** starts three services: `db` (the official `pgvector/pgvector:pg16` image, with a
  **named volume** `pgdata` so data survives restarts, `init.sql` to enable the extension, and a
  health check), `api` (waits until db is healthy, uses `VECTOR_BACKEND=pgvector`) and `ui`
  (waits until the api is healthy, so the two don't race to create the table). Inside Compose,
  services reach each other by **service name**: `db:5432`, not `localhost`.

**Try it**: `docker compose up --build`, then visit http://localhost:8000/docs and http://localhost:8501.
`docker compose ps` shows health; `docker compose down` stops; `down -v` also deletes the data volume.

**Check yourself**: Why does the API use `db` as the hostname? What does `depends_on: condition:
service_healthy` add over plain `depends_on`? Why bake the model into the image?

---

### Stage 13. CI with GitHub Actions (`.github/workflows/ci.yml`)

On every push and pull request, GitHub starts a fresh Ubuntu machine and:
1. starts a real **pgvector service container**
2. installs requirements (with pip caching)
3. runs `pytest`, including the pgvector test
4. runs the benchmark with **real MiniLM embeddings** and the **recall quality gate**
5. uploads `benchmark_latest.md` as a downloadable **artifact**
6. builds the Docker image

So anyone can see that the project builds, passes its tests and meets its quality bar on a
clean machine.

---

## Part 3. What was wrong before, and what changed (your "what I learned" stories)

| # | Problem in the old version | Why it mattered | Fix |
|---|---|---|---|
| 1 | Golden set stored chunk IDs; 4 of 8 were stale after the docs changed | Recall was capped at 50%; the benchmark measured a broken exam | Labels by section number + `resolve_sections()` fails loudly + an integrity test |
| 2 | Fallback answered every question with HIGH confidence and never refused | 100% citation accuracy and 0% refusal were artefacts, not results | Fail closed on LLM errors; a labelled offline baseline that refuses |
| 3 | Chunk ID hashed only the first 64 characters | An edit later in a section kept the old ID | Hash the full content |
| 4 | Headings inside code blocks could split chunks; H2 parents were lost from breadcrumbs | Broken chunks, weaker retrieval | Fence-aware, stack-based breadcrumbs |
| 5 | Tokenizer kept trailing punctuation ("minutes.") | Missed BM25 matches | Identifier-aware tokenizer + stopwords |
| 6 | Verifier checked each cited chunk separately; no number check | Multi-hop claims wrongly flagged; wrong numbers passed | Union of evidence + numeric-consistency check |
| 7 | One Chroma folder for any embedding size | 384-dim vs 768-dim crash | One folder (or table) per model |
| 8 | Only 10 questions, 2 unanswerable | Not meaningful | 40 across tiers, with near-misses |
| 9 | No tests, Docker, pgvector or CI, though the plan promised them | Resume claims weren't backed | All built and tested |
| 10 | Deprecated `on_event`, blocking calls in async, duplicate UI file, `app.py` shadowing | Production hygiene | Lifespan, threadpool, a single `streamlit_app.py` |

---

## Part 4. Your hands-on checklist (do these yourself; this is where the learning sticks)

1. **Set up**: `python -m venv .venv`, activate it, `pip install -r requirements.txt`, then `pytest` (all green).
2. **Run each stage's `__main__`** in order (Stages 1 to 7 above) and read the output.
3. **First real benchmark (free)**: `python -m app.evaluation.run_eval` with `EMBEDDING_PROVIDER=minilm`
   (the first run downloads the model, about 80 MB). These are your real **retrieval** numbers. Save the report.
4. **Get a free Gemini key**: go to https://aistudio.google.com, sign in, choose **Get API key**, then
   **Create API key**. Put it in `.env` as `GEMINI_API_KEY=...` and set `LLM_PROVIDER=gemini`.
   Never paste the key into code or chat.
5. **LLM benchmark**: `python -m app.evaluation.run_eval --modes dense_only,hybrid --judge`. Free-tier
   limits are per minute, and the retry logic handles 429s; if it's slow, add `--limit 20`. These are
   your real **answer, refusal and judge** numbers.
6. **pgvector**: `docker compose up -d db`, set `VECTOR_BACKEND=pgvector`, rerun step 3 and compare.
7. **Full stack**: `docker compose up --build`.
8. **GitHub**: create an empty repo called `docintel` on github.com (no README), then in the docintel folder:
   ```powershell
   git remote add origin https://github.com/<your-username>/docintel.git
   git push -u origin main
   ```
   Open the **Actions** tab and watch CI go green.
9. **Optional re-ranker**: `pip install -r requirements-rerank.txt`, then `--modes hybrid,hybrid_rerank`.
10. **Rebuild one piece from memory**: delete `fusion.py` in a branch and rewrite it until
    `pytest tests/test_sparse_and_fusion.py` passes. Then do the same for the verifier.

---

## Part 5. Glossary

- **RAG**: retrieve relevant text first, then let the LLM answer from it.
- **Hallucination**: a fluent, confident, false statement from an LLM.
- **Chunk**: a retrievable piece of a document.
- **Breadcrumb**: the chain of parent headings above a chunk.
- **Embedding**: a vector of numbers representing meaning.
- **Cosine similarity / distance**: closeness by angle; distance = 1 − similarity.
- **Bi-encoder / cross-encoder**: encode texts separately (fast) / together (accurate).
- **HNSW**: a layered graph index for fast approximate nearest-neighbour search.
- **pgvector**: a Postgres extension adding a `vector` type, distance operators and HNSW/IVFFlat indexes.
- **BM25**: keyword ranking using TF (with saturation k1), IDF and length normalisation b.
- **Sparse vs dense**: word-count representation (mostly zeros) vs a learned numeric vector.
- **RRF**: merge ranked lists by Σ 1/(k + rank).
- **Grounding**: answers supported only by the provided context.
- **Structured output**: forcing the LLM to return JSON matching a schema.
- **Tool use / function calling**: the LLM returns arguments for a function you defined. DocIntel uses it to get structured JSON from Claude.
- **Temperature**: randomness of generation; 0 = deterministic-ish.
- **Fail closed**: on error, choose the safe outcome (refuse), not the convenient one.
- **Golden set**: hand-labelled test questions with expected sources and answers.
- **Hit@k, Recall@k, MRR**: retrieval metrics (found any / found all / ranked high).
- **False refusal**: refusing a question that could have been answered.
- **p95 latency**: the time that 95% of requests come in under.
- **LLM-as-judge**: using an LLM to grade answers against a rubric.
- **NLI**: natural language inference, a model that predicts whether text A entails text B.
- **Exponential backoff with jitter**: wait longer after each failure, with randomness, before retrying.
- **Lifespan**: FastAPI startup/shutdown hook.
- **Image / container / volume**: a Docker recipe result / a running instance / persistent storage.
- **CI / quality gate**: automatic checks on every push / a check that fails the build when quality drops.
