"""
DocIntel - Structure-aware chunker.

Goal: cut documents into retrievable pieces ("chunks") WITHOUT breaking the meaning.

1. Split at Markdown headings (#, ##, ###), so each section (a policy, a procedure,
   an error-code list) stays together. Headings inside ``` code fences are ignored.
2. Keep a breadcrumb of parent headings, e.g.
   "Enterprise Cloud Security ... > 3. Cryptography & Data Protection > 3.1 Encryption at Rest".
   The breadcrumb is indexed with the text, so "encryption" in a parent heading still
   helps a child section be found.
3. Sections longer than max_chars are split on LINE boundaries into overlapping windows
   (about 15% overlap), so no sentence is cut in half and context carries across parts.
4. Every chunk gets a deterministic ID = first 12 hex chars of
   SHA-256(doc_id | section path | part | full text).
   Same content -> same ID (re-ingesting creates no duplicates).
   Changed content -> new ID (an old citation can never silently point at new text).

Run:  python -m app.ingestion.chunker
"""

from __future__ import annotations

import hashlib
import json
import re
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

from app.ingestion.loader import SourceDocument, load_documents

HEADING_RE = re.compile(r"^(#{1,3})\s+(.+?)\s*#*\s*$")
SECTION_NUM_RE = re.compile(r"^(\d+(?:\.\d+)*)\.?\s")


@dataclass
class DocumentChunk:
    chunk_id: str
    doc_id: str
    section_title: str          # full breadcrumb
    section_number: str         # e.g. "3.1" (empty if the heading has no number)
    content: str                # the section body (what the LLM reads and cites)
    char_count: int
    token_estimate: int         # rough: 1 token ~ 4 characters of English
    metadata: Dict[str, Any] = field(default_factory=dict)

    @property
    def index_text(self) -> str:
        """Text used for both embeddings and BM25: breadcrumb + body."""
        return f"{self.section_title}\n{self.content}"


def generate_chunk_id(doc_id: str, section_path: str, part: int, text: str) -> str:
    seed = f"{doc_id}|{section_path}|{part}|{text.strip()}"
    return hashlib.sha256(seed.encode("utf-8")).hexdigest()[:12]


def split_sections(text: str) -> List[Tuple[List[str], str]]:
    """Returns [(heading_path, body)] for every heading, fence-aware.

    heading_path is the stack of headings above the body, e.g. [H1, H2, H3].
    """
    sections: List[Tuple[List[str], str]] = []
    stack: List[Tuple[int, str]] = []   # (level, heading text)
    body: List[str] = []
    in_fence = False

    def flush():
        content = "\n".join(body).strip()
        if content:
            path = [h for _, h in stack] or ["Overview"]
            sections.append((path, content))
        body.clear()

    for line in text.splitlines():
        if line.strip().startswith("```"):
            in_fence = not in_fence
            body.append(line)
            continue
        m = None if in_fence else HEADING_RE.match(line)
        if m:
            flush()
            level = len(m.group(1))
            while stack and stack[-1][0] >= level:
                stack.pop()
            stack.append((level, m.group(2).strip()))
        else:
            body.append(line)
    flush()
    return sections


def window_lines(body: str, max_chars: int, overlap_ratio: float = 0.15) -> List[str]:
    """Split a long body into windows of whole lines, each at most ~max_chars,
    repeating the last ~15% of lines at the start of the next window."""
    lines = body.splitlines()
    windows: List[str] = []
    current: List[str] = []
    size = 0
    for line in lines:
        if current and size + len(line) + 1 > max_chars:
            windows.append("\n".join(current).strip())
            keep_chars, keep = 0, []
            for prev in reversed(current):          # carry overlap forward
                if keep_chars + len(prev) > max_chars * overlap_ratio:
                    break
                keep.insert(0, prev)
                keep_chars += len(prev) + 1
            current, size = keep, keep_chars
        current.append(line)
        size += len(line) + 1
    if current and "\n".join(current).strip():
        windows.append("\n".join(current).strip())
    return windows


def chunk_document(doc: SourceDocument, max_chars: int = 1000) -> List[DocumentChunk]:
    chunks: List[DocumentChunk] = []
    for path, body in split_sections(doc.text):
        breadcrumb = " > ".join(path)
        leaf = path[-1]
        num_match = SECTION_NUM_RE.match(leaf)
        section_number = num_match.group(1) if num_match else ""
        parts = [body] if len(body) <= max_chars else window_lines(body, max_chars)
        for part_no, part_text in enumerate(parts, start=1):
            title = breadcrumb if len(parts) == 1 else f"{breadcrumb} (Part {part_no})"
            chunks.append(DocumentChunk(
                chunk_id=generate_chunk_id(doc.doc_id, breadcrumb, part_no, part_text),
                doc_id=doc.doc_id,
                section_title=title,
                section_number=section_number,
                content=part_text,
                char_count=len(part_text),
                token_estimate=len(part_text) // 4,
                metadata={
                    "source_type": doc.source_type,
                    "is_subdivided": len(parts) > 1,
                    "part_number": part_no,
                },
            ))
    return chunks


def process_all_raw_documents(raw_dir: Path, output_file: Optional[Path] = None,
                              max_chars: int = 1000) -> List[DocumentChunk]:
    all_chunks: List[DocumentChunk] = []
    seen = set()
    for doc in load_documents(raw_dir):
        for c in chunk_document(doc, max_chars=max_chars):
            if c.chunk_id in seen:      # exact duplicate content -> skip (dedup)
                continue
            seen.add(c.chunk_id)
            all_chunks.append(c)
    if output_file:
        output_file.parent.mkdir(parents=True, exist_ok=True)
        output_file.write_text(json.dumps([asdict(c) for c in all_chunks], indent=2), encoding="utf-8")
    return all_chunks


def load_chunks(path: Path) -> List[Dict[str, Any]]:
    """Chunks as plain dicts (what retrieval, generation and the API pass around)."""
    chunks = json.loads(path.read_text(encoding="utf-8"))
    for c in chunks:
        c["index_text"] = f"{c['section_title']}\n{c['content']}"
    return chunks


if __name__ == "__main__":
    from app.config import get_settings

    s = get_settings()
    chunks = process_all_raw_documents(s.raw_dir(), s.chunks_path())
    print(f"[+] {len(chunks)} chunks from {len({c.doc_id for c in chunks})} documents -> {s.chunks_path()}")
    for c in chunks:
        print(f"  {c.chunk_id}  {c.char_count:>4} chars  {c.section_title}")
