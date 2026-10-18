# Stage 4: Grounded Generation, Structured Output & Automated Citation Verification
## Deep Dive Technical Guide & Methodology

---

## 1. The Engineering Problem: The Hallucination & Traceability Crisis

In production enterprise systems, **accuracy without provenance is useless**:
- If an LLM answers: *"The circuit breaker trips after 5 failures."*
- A compliance officer or operations lead will ask: *"Which exact corporate runbook does that come from? What section? What version?"*
- If the LLM fabricated that number from its pre-training data rather than the company's internal runbook, trusting it can cause downtime or regulatory fines.

### The Two Modes of Hallucination in RAG:
1. **Fabricated Facts:** The model generates facts that do not appear anywhere in the retrieved chunks (drawing from pre-trained parametric memory).
2. **Fabricated Citations (Phantom Citations):** The model attaches a bracketed reference like `[Chunk 3]` to a statement, but Chunk 3 actually says nothing about that topic, or Chunk 3 does not even exist in the retrieved context!

---

## 2. The Methodology Behind Grounded Generation

To eliminate both modes of hallucination, **DocIntel** implements a three-part defensive architecture:

```
[ User Question + Retrieved Chunks ]
                 │
                 ▼
 ┌──────────────────────────────────────┐
 │ 1. Grounded System Instruction       │
 │    - Zero Outside Knowledge Rules    │
 │    - Explicit Refusal Protocol       │
 └──────────────────┬───────────────────┘
                    │
                    ▼
 ┌──────────────────────────────────────┐
 │ 2. Pydantic v2 Structured Output     │
 │    - GroundedAnswer Schema           │
 │    - Claim-by-Claim Citation Arrays  │
 └──────────────────┬───────────────────┘
                    │
                    ▼
 ┌──────────────────────────────────────┐
 │ 3. Automated Citation Verifier       │
 │    - Check 1: Chunk ID Existence     │
 │    - Check 2: Lexical Overlap Check  │
 └──────────────────┬───────────────────┘
                    │
                    ▼
 [ Verified Answer + Badge / Flagged Claims ]
```

---

## 3. Pydantic v2 Schema Design (`app/generation/prompts.py`)

Free-form text generation makes auditing impossible. We enforce a **strict JSON schema** using Pydantic:

```python
from pydantic import BaseModel, Field
from typing import List, Literal

class GroundedClaim(BaseModel):
    statement: str = Field(
        description="A distinct factual claim made in the answer."
    )
    supporting_chunk_ids: List[str] = Field(
        description="List of exact Chunk IDs from the provided context that verify this claim."
    )

class GroundedAnswer(BaseModel):
    has_sufficient_context: bool = Field(
        description="Set to True if the question is answerable from context; False if context is missing or incomplete."
    )
    direct_answer: str = Field(
        description="Clear, professional answer synthesizing facts from context with bracketed citations e.g. [chunk_id]."
    )
    claims: List[GroundedClaim] = Field(
        default_factory=list,
        description="Atomic breakdown of factual claims with their exact supporting chunk citations."
    )
    confidence_level: Literal["HIGH", "MEDIUM", "LOW", "REFUSAL"] = Field(
        description="Confidence assessment based strictly on context completeness."
    )
    refusal_reason: str = Field(
        default="",
        description="Explanation if refusing to answer due to missing or ambiguous context."
    )
```

### The System Prompt Guardrail:
```text
You are DocIntel, an enterprise compliance and engineering Q&A assistant operating under zero-hallucination rules.

CRITICAL OPERATIONAL RULES:
1. GROUNDING ONLY: Never guess, infer, or extrapolate from outside world knowledge. Every fact must be explicitly stated in the context.
2. CITATIONS: Every claim must be tied to its exact supporting chunk_id in the claims list and bracketed in the text e.g. [chunk_id].
3. UNANSWERABLE HANDLING: If the context does not contain the answer, you MUST set has_sufficient_context=false, set confidence_level="REFUSAL", provide a polite refusal statement in direct_answer, and explain what is missing in refusal_reason.
4. TYPE INTEGRITY: Return your response strictly matching the requested JSON schema.
```

---

## 4. The Citation Verification Engine (`app/generation/verifier.py`)

Even with strict prompts, models can occasionally hallucinate citation IDs.
The **Citation Verifier** runs a programmatic post-generation audit before any response reaches the user:

### Check 1: Chunk ID Provenance
It compares every `supporting_chunk_ids` entry against the set of chunk IDs that were actually retrieved by the hybrid search engine:
```python
if cid not in retrieved_chunk_map:
    hallucinated_citations.append({
        "statement": claim.statement,
        "invalid_chunk_id": cid,
        "reason": "Model cited a chunk ID that was never retrieved."
    })
```

### Check 2: Lexical N-Gram Overlap
It extracts content words (excluding stopwords) from the claim and verifies that a minimum threshold ($\ge 35\%$) appears in the cited chunk's text:
```python
chunk_text = retrieved_chunk_map[cid].lower()
claim_words = [w for w in claim_text.split() if len(w) > 3 and w not in stopwords]
matched_words = [w for w in claim_words if w in chunk_text]
overlap_ratio = len(matched_words) / max(len(claim_words), 1)

if overlap_ratio < min_keyword_overlap:
    unsupported_claims.append({
        "statement": claim.statement,
        "cited_chunk_id": cid,
        "overlap_score": round(overlap_ratio, 2)
    })
```

### Check 3: Citation Accuracy Calculation
$$\text{Citation Accuracy \%} = \frac{\text{Count of Fully Verified Claims}}{\text{Total Claims Made}} \times 100$$

If all claims pass, the response receives a `PASS` status and a green verified badge. If any claim fails, it is flagged with the exact offending statement.

---

## 5. Interview Talking Points & Failure Modes

### Interviewer Question:
> *"How do you prevent hallucinations in your RAG pipeline, and how do you ensure the LLM didn't invent its citations?"*

### Candidate Response:
> *"Most systems simply trust the LLM when it outputs a footnote. In DocIntel, I built a two-stage verification barrier: First, I enforced Pydantic structured output requiring the model to decompose its answer into atomic claims, each tagged with its supporting chunk IDs. Second, I implemented an automated post-generation auditor that validates two invariants: (1) that the cited chunk ID was actually retrieved in the top-k candidate set, and (2) that the cited chunk exhibits sufficient lexical n-gram overlap with the claim statement. If citations fail or context is insufficient, the system triggers an explicit refusal rather than presenting an unverified answer."*
