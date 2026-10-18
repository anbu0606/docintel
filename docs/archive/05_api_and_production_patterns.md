# Stage 5B: FastAPI Serving, Interactive UI & Forward Deployed Engineering (FDE) Patterns
## Deep Dive Technical Guide & Methodology

---

## 1. The Engineering Problem: From Notebook to Production Microservice

A Python script running in a terminal or Jupyter notebook is not an enterprise software product. To be useful in a corporate environment:
1. **It must expose a typed REST API** so internal applications (customer support portals, Slack bots, developer portals) can query it.
2. **It must be stateless and concurrent**, handling multiple simultaneous requests without reloading models or re-indexing files from scratch.
3. **It must emit telemetry and health indicators** (latency in milliseconds, indexed chunk counts, source breakdown) for observability.
4. **It must provide an intuitive inspection UI** so non-technical stakeholders (compliance officers, product managers) can audit answers and verify citations.

---

## 2. FastAPI Microservice Architecture (`app/api/main.py`)

### 2.1 Component Lifecycle & Resource Caching
Loading vector models and indexing documents takes time. In production, this must happen **once at startup**, not on every incoming HTTP request:

```python
# app/api/main.py
retriever: Optional[HybridRetriever] = None
generator: Optional[GroundedGenerator] = None

@app.on_event("startup")
def startup_event():
    global retriever, generator
    # Loaded once into memory, reused across all requests
    retriever = HybridRetriever(DATA_DIR)
    generator = GroundedGenerator()
```

### 2.2 Strict Request & Response Contracts
Every request is strictly validated via Pydantic models:
```python
class QueryRequest(BaseModel):
    query: str = Field(..., example="What does error code ERR-KMS-009 indicate?")
    top_k: int = Field(default=3, ge=1, le=10)
    mode: str = Field(default="hybrid", pattern="^(hybrid|dense_only|sparse_only)$")

class QueryResponse(BaseModel):
    query: str
    direct_answer: str
    has_sufficient_context: bool
    confidence_level: str
    refusal_reason: str
    claims: List[ClaimResponse]
    retrieved_sources: List[Dict[str, Any]]
    citation_audit: Dict[str, Any]
    latency_ms: float
```

### 2.3 Endpoints
- `POST /v1/query`: Core endpoint that runs retrieval, answer synthesis, and citation verification, returning the audited answer with exact latency in milliseconds.
- `GET /v1/health`: Liveness probe reporting service status and total indexed chunk count for container orchestration (Kubernetes / Docker).

---

## 3. Interactive Streamlit UI Architecture (`ui/streamlit_app.py`)

The Streamlit interface acts as the **executive demo interface**:

### Key Architectural Patterns in the UI:
1. **Resource Caching (`@st.cache_resource`):**
   ```python
   @st.cache_resource
   def load_components():
       retriever = HybridRetriever(DATA_DIR)
       generator = GroundedGenerator()
       return retriever, generator
   ```
   Ensures the embedding model and indexes remain hot in memory across browser re-renders.
2. **Side-by-Side Strategy Selector:**
   Allows reviewers to toggle between:
   - `🔀 Hybrid (Dense + BM25 RRF)`
   - `🧠 Dense Vector Only (Semantic)`
   - `🔤 Sparse BM25 Only (Exact Match)`
   This lets you demonstrate live on camera how hybrid search catches error codes that dense-only misses!
3. **Citation Provenance Drawer:**
   Each retrieved chunk is displayed in an expandable accordion showing its unique chunk ID, parent section title, match source (`['dense', 'sparse']`), and full text.
4. **Benchmark Analytics Tab:**
   Pulls live numbers directly from `data/processed/benchmark_report.json` to display the headline delta cards and comparison table.

---

## 4. The Forward Deployed Engineer (FDE) Operational Playbook

When interviewing for a Forward Deployed Engineer role at companies like Palantir, Scale AI, Databricks, or enterprise AI consultancies, you are being evaluated on **how you execute on client site**:

```
                       The 5-Step FDE Deployment Playbook
                       
  ┌─────────────────┐      ┌─────────────────┐      ┌─────────────────┐
  │ 1. Ingestion    │      │ 2. Retrieval    │      │ 3. Guardrails   │
  │    Audit        │ ───► │    Tuning       │ ───► │    & Prompts    │
  │ - File hygiene  │      │ - Sparse/Dense  │      │ - Pydantic schema│
  │ - AST chunking  │      │ - RRF weighting │      │ - Refusal rules │
  └─────────────────┘      └─────────────────┘      └─────────────────┘
                                                             │
                                                             ▼
  ┌─────────────────┐                               ┌─────────────────┐
  │ 5. Executive    │                               │ 4. Golden Set   │
  │    Handoff      │ ◄──────────────────────────── │    Eval Suite   │
  │ - Streamlit demo│                               │ - 40 test cases │
  │ - SLA numbers   │                               │ - Recall & delta│
  └─────────────────┘                               └─────────────────┘
```

### The FDE Talking Points in Interviews:
1. **Day 1–3 (Ingestion):** *"I inspect the client's document repository, identify document structures (PDFs, Markdown, tables), and implement structure-aware chunking to prevent broken procedures."*
2. **Day 4–7 (Retrieval):** *"I establish both semantic (dense) and keyword (BM25) indexes to accommodate natural language questions as well as client-specific acronyms, schemas, and error codes."*
3. **Day 8–10 (Safety & Citations):** *"I lock down generation with Pydantic structured output and automated citation verification, guaranteeing that every claim traces to an immutable chunk ID."*
4. **Day 11–14 (Evaluation & Handoff):** *"I construct a 40-question golden dataset with the client's subject-matter experts, measure baseline retrieval recall, and deliver a production-ready API and UI with measurable SLA numbers."*

---

## 5. Interview Talking Points & Failure Modes

### Interviewer Question:
> *"How would you deploy and demonstrate this system to an enterprise customer who is skeptical about AI reliability?"*

### Candidate Response:
> *"I packaged the entire DocIntel pipeline into a containerized FastAPI service with an interactive Streamlit audit dashboard. In customer demos, rather than showing a black-box chatbot, I present the three-part verification screen: the direct answer, the green citation audit badge, and the expandable source drawer showing the exact chunk IDs and text where each fact originated. Crucially, I open the Evaluation tab to show objective benchmark numbers: 100% citation verification accuracy and a +12.5% retrieval improvement over naive vector search across a curated test suite."*
