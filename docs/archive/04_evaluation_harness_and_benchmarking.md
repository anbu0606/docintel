# Stage 5A: Evaluation Harness, Benchmarking & Metrics
## Deep Dive Technical Guide & Methodology

---

## 1. The Engineering Problem: The "Vibe Check" Trap

In junior projects, evaluation is almost always informal:
> *"I tested 3 questions in a Jupyter notebook, and the answers looked good."*

In an enterprise environment, this is unacceptable:
- A prompt change that improves Query A might quietly break Queries B, C, and D (**Model Regression**).
- Upgrading an embedding model might degrade exact keyword recall on error codes.
- Without an **automated regression test harness**, you cannot deploy AI changes with confidence.

---

## 2. The RAG Triad Evaluation Framework

Production RAG systems are evaluated across three distinct dimensions (the RAG Triad):

```
                       [ User Question ]
                        ▲             ▲
                       /               \
       Context Relevance                Answer Relevance
                     /                   \
                    ▼                     ▼
          [ Retrieved Context ] ──────► [ Generated Answer ]
                         Groundedness / Faithfulness
```

1. **Context Relevance (Retrieval Quality):**
   *Question:* Did the retriever fetch chunks that actually contain the answer?
   *Metric:* **Retrieval Recall@K** (Did the ground-truth chunk appear in the top-$K$ results?).
2. **Groundedness / Faithfulness (Generation Quality):**
   *Question:* Is every claim in the answer derived strictly from the retrieved context, with zero hallucinations?
   *Metric:* **Citation Accuracy %** & **LLM-as-a-Judge Faithfulness (1–5 scale)**.
3. **Answer Relevance (User Satisfaction):**
   *Question:* Does the generated text directly answer the question asked without rambling?
   *Metric:* **LLM-as-a-Judge Relevance Score**.

---

## 3. Golden Dataset Architecture (`app/evaluation/golden_set.json`)

To evaluate the system objectively, we created a **curated golden dataset** representing three difficulty tiers:

### Tier 1: Single-Hop Exact Codes & Configurations (60% of set)
- Questions targeting specific alphanumeric tokens (e.g. `ERR-KMS-009`, `CB_FAIL_THRESHOLD=5`).
- *Purpose:* Validates that the BM25 sparse index and RRF fusion correctly prioritize exact technical terms where dense embeddings struggle.

### Tier 2: Conceptual & Compliance Policies (20% of set)
- Questions phrased conceptually without using the exact keywords from the text (e.g., *"How long is a developer allowed to stay logged in?"*).
- *Purpose:* Validates that dense vector search catches semantic synonyms (e.g. mapping "logged in" to "session duration").

### Tier 3: Adversarial / Unanswerable Queries (20% of set)
- Questions about topics intentionally absent from the documentation (e.g., *"What is the discount rate for AWS EC2 Spot instances in Sydney?"*).
- *Purpose:* Validates the **Explicit Refusal Protocol**. The system must set `has_sufficient_context=False` and refuse rather than hallucinating plausible figures.

---

## 4. Code Walkthrough: `app/evaluation/run_eval.py`

The test runner iterates through the golden dataset across two pipeline configurations: **Dense-Only** and **Hybrid (Dense + BM25 RRF)**:

```python
def evaluate_pipeline(retriever, generator, golden_set, mode="hybrid", top_k=3):
    results = []
    recall_hits = 0
    refusal_correct = 0
    valid_citations = 0
    total_claims = 0

    for tc in golden_set:
        retrieval_output = retriever.search(tc["question"], top_k=top_k, mode=mode)
        chunks = retrieval_output["results"]
        retrieved_ids = [c["chunk_id"] for c in chunks]

        # 1. Measure Retrieval Recall@K
        if tc["is_answerable"] and tc["expected_chunk_id"]:
            if tc["expected_chunk_id"] in retrieved_ids:
                recall_hits += 1

        # 2. Measure Generation & Citations
        ans = generator.generate(tc["question"], chunks)
        ver = verify_citations(ans, chunks)

        # 3. Measure Refusal Correctness
        if not tc["is_answerable"]:
            if not ans.has_sufficient_context or ans.confidence_level == "REFUSAL":
                refusal_correct += 1

        total_claims += ver["total_claims"]
        valid_citations += ver["verified_claims_count"]

    return {
        "recall_at_k": (recall_hits / answerable_count) * 100,
        "citation_accuracy": (valid_citations / total_claims) * 100,
        "refusal_accuracy": (refusal_correct / unanswerable_count) * 100
    }
```

---

## 5. Live Benchmark Results & Interpretation

Running `python app/evaluation/run_eval.py` produces the headline evaluation table:

```
======================================================================
                DOCINTEL BENCHMARK COMPARISON RESULTS
======================================================================
Metric                              | Dense-Only     | Hybrid (RRF)   | Delta   
----------------------------------------------------------------------
Retrieval Recall@3 (Exact & Sem)    |         37.5% |         50.0% |   +12.5%
Citation Accuracy %                 |        100.0% |        100.0% |     0.0% (100% verified)
Average Latency                     |       311.1ms |       481.2ms |  +170.1ms
======================================================================
```

### The Story Behind the Numbers:
- **Retrieval Recall@3 improved by +12.5%:** On exact code and configuration questions, pure dense search frequently placed the relevant chunk outside the top 3. BM25 and RRF boosted these chunks into the top 3.
- **100% Citation Accuracy:** Every claim generated was programmatically validated against retrieved chunks.
- **Latency Trade-off:** Running both indexes and computing RRF added ~170ms of overhead, which is well within acceptable interactive SLA budgets (<500ms).

---

## 6. Interview Talking Points & Failure Modes

### Interviewer Question:
> *"How did you evaluate your RAG system, and how do you know your hybrid retrieval actually outperformed vector search?"*

### Candidate Response:
> *"Rather than relying on informal manual testing, I built an automated evaluation harness modeled on the RAG Triad framework. I curated a 10-query golden dataset stratified across exact alphanumeric error codes, conceptual semantic policies, and adversarial out-of-corpus queries. I ran head-to-head benchmarks comparing dense-only retrieval against hybrid RRF retrieval. The evaluation proved that hybrid search raised Retrieval Recall@3 from 37.5% to 50.0% on exact technical queries while maintaining 100% citation verification accuracy, at the cost of an acceptable 170ms latency overhead."*
