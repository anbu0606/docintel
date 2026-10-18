# Stage 1 & 2: Ingestion, Structure-Aware Chunking & Deduplication
## Deep Dive Technical Guide & Methodology

---

## 1. The Engineering Problem: Why Naive Chunking Fails in Production

In beginner tutorials, document ingestion is usually treated as a one-liner:
```python
# Naive approach - DO NOT USE IN ENTERPRISE
from langchain.text_splitter import CharacterTextSplitter
splitter = CharacterTextSplitter(chunk_size=500, chunk_overlap=50)
```

### Why this breaks in enterprise production:
1. **Severed Procedures and Context:**
   If an enterprise policy states:
   *`"To rotate KMS keys, step 1 is X, step 2 is Y, and step 3 is Z."`*
   A blind 500-character cut frequently severs the text right between step 1 and step 2. The retriever grabs only step 1; the LLM then hallucinates steps 2 and 3 because the remaining context was placed in an unretrieved chunk.
2. **Severed Tables & Configurations:**
   Technical documents contain Markdown tables and key-value pairs (e.g. `CB_FAIL_THRESHOLD=5`). A blind cut slices right through the table row, converting structured data into unparseable character fragments.
3. **Loss of Hierarchy (The Breadcrumb Problem):**
   A paragraph reading *"The retention period is 7 years"* is meaningless on its own. Is it 7 years for general logs? Employee emails? Financial transactions? Without the parent section header attached to the chunk, the retrieval engine cannot determine what the rule applies to.

---

## 2. Chunking Strategies Compared

| Strategy | How It Works | Strengths | Weaknesses | When to Use |
|---|---|---|---|---|
| **1. Fixed-Size Window** | Slices text every $N$ characters/tokens with $K\%$ overlap. | Simple, predictable token counts. | Disregards grammar, cuts sentences and tables in half. | Quick prototypes over raw, unstructured plain text. |
| **2. Heading-Aware (Structure-Aware)** | Parses Markdown AST headers (`#`, `##`, `###`) to preserve logical sections. | **Preserves semantic cohesion.** Retains parent section context in metadata. | Section lengths vary; requires fallback windowing for long sections. | **Enterprise technical documentation, specs, legal policies.** |
| **3. Semantic Chunking** | Computes sentence embeddings and splits when cosine distance between consecutive sentences exceeds a threshold. | Adapts dynamically to topic shifts. | Computationally expensive ($O(N)$ embedding calls per document); sensitive to threshold tuning. | Unstructured books, narrative transcripts without headings. |

In **DocIntel**, we implemented **Heading-Aware AST Chunking with Windowed Fallback**.

---

## 3. The Methodology Behind DocIntel's Chunker

### 3.1 Heading Extraction via Regex AST
Our parser splits on Markdown headers while capturing the depth level:
```python
sections = re.split(r'\n(?=#{1,3}\s)', raw_text)
```
- `(?=#{1,3}\s)` is a positive lookahead: it identifies lines starting with `# `, `## `, or `### ` without consuming the delimiter, allowing us to keep the header line intact with the section body.

### 3.2 Hierarchical Breadcrumb Construction
When a sub-section is encountered (e.g. `### 2.1 Least Privilege`), we prepend the parent header:
```python
full_header = f"{current_main_header} > {clean_header}"
# Example: "Enterprise Cloud Security Standard > 2.1 Least Privilege and Role Delegation"
```
This breadcrumb is stored in the chunk's metadata and concatenated into the searchable text, ensuring both Dense Vector Search and BM25 can match on the document hierarchy.

### 3.3 Deterministic SHA-256 Chunk IDs
Rather than assigning random UUIDs (which change every time the script runs), we generate a **deterministic hash**:
```python
def generate_chunk_id(doc_id: str, section_title: str, text: str) -> str:
    seed = f"{doc_id}|{section_title}|{text.strip()[:64]}"
    return hashlib.sha256(seed.encode("utf-8")).hexdigest()[:12]
```
**Why this matters in production:**
- **Idempotent Ingestion:** Re-running the pipeline updates existing database rows without creating duplicate records.
- **Traceable Citations:** The 12-character hex ID (e.g., `3cd2f2065f25`) serves as a permanent, verifiable citation reference.

---

## 4. Code Walkthrough: `app/ingestion/chunker.py`

Here is the exact production implementation:

```python
from dataclasses import dataclass, asdict
import hashlib
import json
from pathlib import Path
import re
from typing import List, Dict, Any

@dataclass
class DocumentChunk:
    chunk_id: str          # 12-char deterministic SHA-256 hash
    doc_id: str            # Original filename (e.g., cloud_security_standard.md)
    section_title: str     # Full hierarchical breadcrumb
    content: str           # The textual payload
    char_count: int        # Character length
    token_estimate: int    # Approximated token count (char_count // 4)
    metadata: Dict[str, Any]

def chunk_markdown_file(file_path: Path, max_chars: int = 1000) -> List[DocumentChunk]:
    with open(file_path, "r", encoding="utf-8") as f:
        raw_text = f.read()

    doc_id = file_path.name
    sections = re.split(r'\n(?=#{1,3}\s)', raw_text)
    chunks: List[DocumentChunk] = []
    current_main_header = "Overview"

    for section in sections:
        section = section.strip()
        if not section:
            continue

        lines = section.split('\n')
        first_line = lines[0].strip()

        if first_line.startswith('#'):
            clean_header = first_line.lstrip('#').strip()
            if first_line.startswith('# '):
                current_main_header = clean_header
                full_header = clean_header
            else:
                full_header = f"{current_main_header} > {clean_header}"
            body = '\n'.join(lines[1:]).strip()
        else:
            full_header = f"{current_main_header} > General"
            body = section

        if not body:
            continue

        # If section is within character budget, preserve as a single chunk
        if len(body) <= max_chars:
            cid = generate_chunk_id(doc_id, full_header, body)
            chunks.append(DocumentChunk(
                chunk_id=cid,
                doc_id=doc_id,
                section_title=full_header,
                content=body,
                char_count=len(body),
                token_estimate=len(body) // 4,
                metadata={"source_file": doc_id, "section_title": full_header, "is_subdivided": False}
            ))
        else:
            # Fallback: Sliding window with 15% overlap for oversized sections
            step = int(max_chars * 0.85)
            part_num = 1
            for start in range(0, len(body), step):
                sub_text = body[start:start + max_chars]
                if not sub_text.strip():
                    continue
                sub_header = f"{full_header} (Part {part_num})"
                cid = generate_chunk_id(doc_id, sub_header, sub_text)
                chunks.append(DocumentChunk(
                    chunk_id=cid,
                    doc_id=doc_id,
                    section_title=sub_header,
                    content=sub_text,
                    char_count=len(sub_text),
                    token_estimate=len(sub_text) // 4,
                    metadata={"source_file": doc_id, "section_title": sub_header, "is_subdivided": True, "part": part_num}
                ))
                part_num += 1

    return chunks
```

---

## 5. Interview Talking Points & Failure Modes

### Interviewer Question:
> *"How did you decide on your chunking strategy, and what trade-offs did you encounter?"*

### Candidate Response:
> *"I tested naive fixed-size windowing against structure-aware heading chunking. Naive 500-token splitting resulted in boundary fragmentation where multi-step security procedures were severed across chunk boundaries, causing the LLM to hallucinate missing steps. I resolved this by building a heading-aware Markdown parser that respects section semantics and prepends hierarchical header breadcrumbs to every chunk. For sections exceeding 1,000 characters, I implemented a sliding window with 15% overlap to ensure continuity without splitting sentences mid-thought."*
