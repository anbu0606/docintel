"""
DocIntel - Document loader (Markdown + PDF).

Turns every file in data/raw into a SourceDocument with Markdown-style text, so the
chunker only ever has to understand one format.

* .md / .markdown -> read as-is (headings already carry the structure)
* .pdf            -> text extracted per page with pypdf; each page becomes a
                     "## Page N" section. PDFs have no reliable heading markup, so
                     page boundaries are the honest structural unit we can recover.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import List

SUPPORTED = {".md", ".markdown", ".pdf"}


@dataclass
class SourceDocument:
    doc_id: str      # file name, used in citations
    text: str        # markdown-style text
    source_type: str  # "markdown" or "pdf"


def load_pdf_as_markdown(path: Path) -> str:
    from pypdf import PdfReader

    reader = PdfReader(str(path))
    title = (reader.metadata.title if reader.metadata and reader.metadata.title else path.stem)
    parts = [f"# {title}"]
    for i, page in enumerate(reader.pages, start=1):
        text = (page.extract_text() or "").strip()
        if text:
            parts.append(f"## Page {i}\n{text}")
    return "\n\n".join(parts)


def load_documents(raw_dir: Path) -> List[SourceDocument]:
    docs: List[SourceDocument] = []
    for path in sorted(raw_dir.iterdir()):  # sorted => same order every run => reproducible
        suffix = path.suffix.lower()
        if suffix not in SUPPORTED:
            continue
        if suffix == ".pdf":
            docs.append(SourceDocument(path.name, load_pdf_as_markdown(path), "pdf"))
        else:
            docs.append(SourceDocument(path.name, path.read_text(encoding="utf-8"), "markdown"))
    return docs
